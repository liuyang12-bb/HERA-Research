"""One ResNet18 CUDA training process with audited batch order and Job accounting."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns, time_ns

from experiments.hera.h2_5 import workloads
from experiments.hera.h2_5.collect import write_json
from experiments.hera.h2_6.worker import CpuBatches, HostSampler, _step
from experiments.hera.h2_6.pressure import wait_for
from experiments.hera.h3_5.environment import MIB, leaf_control, load


class AuditedBatches(CpuBatches):
    def __init__(self, *args, audited_microbatches):
        self.consumed = 0
        self.audit_count = audited_microbatches
        self.preprocessed = sha256()
        super().__init__(*args)

    def batch(self):
        x, y = super().batch()
        if self.audit_count:
            self.preprocessed.update(x.numpy().tobytes())
            self.preprocessed.update(y.numpy().tobytes())
            self.audit_count -= 1
        self.consumed += len(y)
        return x, y


def model_digest(model):
    digest = sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(tensor.detach().numpy().tobytes())
    return digest.hexdigest()


def put(path, payload):
    temp = path.with_suffix(".partial")
    write_json(temp, payload)
    temp.replace(path)


def point():
    return {"unix_ns": time_ns(), "monotonic_ns": perf_counter_ns()}


def train(request, gate, trace):
    import psutil

    design, device = request["design"], request["device"]
    plan = request["plan_name"]
    os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = design["cublas_workspace_config"]
    import numpy as np
    import PIL
    import torch
    import torchvision

    runtime = {"python": ".".join(str(n) for n in sys.version_info[:3]), "torch": str(torch.__version__),
               "torchvision": str(torchvision.__version__), "cuda": torch.version.cuda, "os": platform.platform(),
               "numpy": np.__version__, "pillow": PIL.__version__, "psutil": psutil.__version__}
    for key in ("torch", "torchvision", "cuda", "numpy", "pillow"):
        if runtime[key] != design[key]:
            raise RuntimeError(f"Runtime lock mismatch for {key}: {runtime[key]}")
    control = leaf_control(design, plan)
    process = psutil.Process()
    affinity = request["affinity"]
    process.cpu_affinity(affinity)
    if sorted(process.cpu_affinity()) != affinity:
        raise RuntimeError("Worker CPU affinity readback did not match the group")
    memory = design["memory_guard"]
    if psutil.virtual_memory().available < memory["absolute_emergency_mib"]*MIB:
        raise MemoryError("Emergency memory reserve at CUDA initialization")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!=device["sku"]:
        raise RuntimeError("Cannot bind this process to the selected physical device")
    props = torch.cuda.get_device_properties(0)
    reported_uuid = getattr(props, "uuid", None)
    if reported_uuid is not None:
        reported_uuid = str(reported_uuid)
        if reported_uuid.removeprefix("GPU-").lower() != device["uuid"].removeprefix("GPU-").lower():
            raise RuntimeError("CUDA reported a different GPU UUID")
    free, total = torch.cuda.mem_get_info()
    ceiling = design["allocator_guard_mib"]*MIB
    if abs(total - device["vram_capacity_bytes"]) > MIB or free < ceiling:
        raise MemoryError("CUDA memory inventory or allocator guard did not match")
    torch.cuda.set_per_process_memory_fraction(min(.9, ceiling/total))
    torch.manual_seed(request["seed"])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = design["deterministic_cudnn"]
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    runtime["cudnn"] = torch.backends.cudnn.version()
    if psutil.virtual_memory().available < memory["before_group_mib"]*MIB:
        raise MemoryError("Host reserve before input and model initialization")

    data = Path(request["data"])
    dataset = workloads.dataset_info(data, design["model"])
    if dataset != request["dataset"]:
        raise ValueError("Verified training dataset identity changed")
    need = (design["warmup_steps"] + design["steady_steps"])*design["global_batch"]
    loader = AuditedBatches(data/"train.bin", need, design["microbatch"], design["workers"],
                            audited_microbatches=design["accumulation"])
    try:
        model = workloads.build_model(design["model"])
        digest = model_digest(model)
        model = model.to("cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=.0001)
        trace["phases"]["warmup_start"] = point()
        for _ in range(design["warmup_steps"]):
            trace["warmup"].append(_step(torch, model, loader, optimizer, design["accumulation"]))
        watch = list(model.parameters())[-2]
        initial = watch.detach().clone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        trace["phases"]["ready"] = point()
        put(gate/"ready.json", {"affinity": affinity, "child_control": control.controls,
                               "gpu_uuid": device["uuid"], "phase": trace["phases"]["ready"]})
        wait_for(Path(request["start_path"]), design["timeout_seconds"])

        cpu0 = control.observe()
        sampler = HostSampler(design["poll_seconds"], device["uuid"])
        try:
            with sampler:
                trace["phases"]["steady_start"] = point()
                for _ in range(design["steady_steps"]):
                    if psutil.virtual_memory().available < memory["absolute_emergency_mib"]*MIB:
                        raise MemoryError("Emergency reserved Host memory reached during steady training")
                    trace["steps"].append(_step(torch, model, loader, optimizer, design["accumulation"]))
                torch.cuda.synchronize()
                trace["phases"]["steady_end"] = point()
        finally:
            trace["samples"] = [{**row, **host, "child_rss_bytes": row["process_tree_rss_bytes"]-row["trainer_rss_bytes"]
                                 if row["process_tree_rss_bytes"] is not None and row["trainer_rss_bytes"] is not None else None}
                                for row, host in zip(sampler.export(), sampler.memory_points, strict=True)]
        cpu1 = control.observe()
        elapsed = (trace["phases"]["steady_end"]["monotonic_ns"]-trace["phases"]["steady_start"]["monotonic_ns"])/1e9
        delta = torch.linalg.vector_norm(watch.detach()-initial).item()
        if loader.consumed != need or not delta > 0:
            raise RuntimeError("Training did not consume all samples or update watched parameters")
        parent = request["parent_control"]
        leaf_bp = int(control.controls["cpu_value"])
        result = {"schema_version": 1, "source_class": "MEASURED_TRAINING", "group_id": request["group_id"],
                  "worker_id": request["worker_id"], "repeat": request["repeat"], "seed": request["seed"],
                  "plan_name": plan, "scope": request["scope"], "host_label": request["host_label"],
                  "config_sha256": request["config_sha256"], "collector_files": request["collector_files"],
                  "workload": {key: design[key] for key in ("model", "global_batch", "microbatch", "accumulation",
                                                           "precision", "optimizer", "workers", "pin_memory",
                                                           "deterministic_cudnn", "cublas_workspace_config")},
                  "dataset": dataset, "device": {**device, "cuda_reported_uuid": reported_uuid,
                                                 "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                                                 "cuda_vram_free_before_training_bytes": int(free),
                                                 "allocator_limit_bytes": ceiling},
                  "runtime": runtime, "control": {"parent": parent,
                      "child_requested_bp": design["windows_control"]["plans"][plan]["relative_child_basis_points"],
                      "child_readback_bp": leaf_bp, "unit": control.controls["cpu_unit"], "affinity": affinity,
                      "effective_system_bp": leaf_bp*parent["readback_bp"]//10000 if parent["basis"]=="SYSTEM" else None,
                      "child_commit_limit_bytes": control.controls["memory_limit_bytes"]},
                  "semantics": {"sample_order": workloads.SAMPLE_ORDER, "initial_state_sha256": digest,
                                "first_global_batch_sha256": loader.preprocessed.hexdigest(),
                                "ordered_samples": loader.consumed, "parameter_delta_l2": delta},
                  "steady_wall_s": elapsed, "cpu": {"job_before": cpu0, "job_after": cpu1,
                      "tree_cpu_seconds": cpu1["cpu_seconds"]-cpu0["cpu_seconds"],
                      "cpu_seconds_per_wall_second": (cpu1["cpu_seconds"]-cpu0["cpu_seconds"])/elapsed,
                      "throttled_events": None, "throttled_seconds": None},
                  "ram": {"job_commit_peak_bytes": cpu1["limit_memory_peak"],
                      "pinned_input_bytes": 0, "pinned_total_bytes": None, "numa": None,
                      "input_pipeline": "same file-backed CIFAR member and bounded two-thread prefetch"},
                  "gpu": {"allocated_peak_bytes": int(torch.cuda.max_memory_allocated()),
                          "reserved_peak_bytes": int(torch.cuda.max_memory_reserved()),
                          "per_process_device_vram_bytes": None}, **trace}
    finally:
        loader.close()
    trace["phases"]["exit"] = point()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    args = parser.parse_args()
    gate = args.request.parent
    trace = {"phases": {"initialization_start": point()}, "warmup": [], "steps": [], "samples": []}
    try:
        result = train(load(args.request), gate, trace)
    except Exception as error:
        trace["phases"]["failure"] = point()
        put(gate/"failure.json", {"error_type": type(error).__name__, **trace})
        raise
    put(gate/"result.json", result)
    print(f"phase=complete steady_steps={len(result['steps'])} wall_s={result['steady_wall_s']:.6f}", flush=True)


if __name__ == "__main__":
    main()
