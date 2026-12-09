"""Collect independent long-window CUDA runs using H2.6 training semantics."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, time_ns
import traceback

from experiments.hera.h2_4.calibration.limits import WindowsControls
from experiments.hera.h2_5 import workloads
from experiments.hera.h2_5.collect import sanitized_log, write_json
from experiments.hera.h2_5.profiles import bind, stamp, validate
from experiments.hera.h2_5.trainer import probe_gpu
from experiments.hera.h2_6.collect import DESIGN as BASE_DESIGN
from experiments.hera.h2_6.pressure import MIB
from experiments.hera.h2_6.worker import CpuBatches, HostSampler, _profile, _step


DESIGN = Path(__file__).with_name("design.json")
MODULE = "experiments.hera.h2_7.long_window"
SCOPE = "MEASURED_TRAINING_LONG_WINDOW"


def trials(config, models):
    order_rng = random.Random(config["order_seed"])
    for repeat, seed in enumerate(config["repeat_seeds"]):
        group = [
            {"id": f"h27-{model}-w2-q{quota}-r{repeat}", "model": model, "workers": config["workers"],
             "quota_bp": quota, "repeat": repeat, "seed": seed, "host_label": "win-rtx3060-laptop",
             "plan_name": f"{model}-w2-q{quota}"}
            for model in models for quota in config["windows_cpu_rate_bp"]
        ]
        order_rng.shuffle(group)
        yield from group


def blocks(raw, size):
    return [
        {"first_step": start + 1, "last_step": start + len(chunk),
         "mean_step_seconds": mean(row["step_seconds"] for row in chunk),
         "mean_loader_wait_seconds": mean(row["loader_wait_seconds"] for row in chunk)}
        for start in range(0, len(raw), size) if (chunk := raw[start:start + size])
    ]


def _measure(task, raw):
    import numpy
    import psutil

    base, cfg, device, trial = (task[name] for name in ("base", "config", "device", "trial"))
    directory = Path(task["data"])
    dataset = workloads.dataset_info(directory, trial["model"])
    started = stamp()
    os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    import torch
    import torchvision

    controls = WindowsControls(trial["quota_bp"], base["A"]["job_commit_mib"] * MIB)
    trainer = psutil.Process()
    affinity = sorted(trainer.cpu_affinity())[:base["affinity_logical_cpus"]]
    trainer.cpu_affinity(affinity)
    if sorted(trainer.cpu_affinity()) != affinity:
        raise RuntimeError("CPU affinity did not read back")
    if psutil.virtual_memory().available < base["host_minimum_available_mib"] * MIB:
        raise MemoryError("Host RAM startup reserve")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != device["sku"]:
        raise RuntimeError("Original GPU SKU could not be bound")
    torch.manual_seed(trial["seed"])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    ceiling = base["allocator_guard_mib"] * MIB
    if free < ceiling:
        raise MemoryError("H2.6 allocator guard is unavailable on the device")
    torch.cuda.set_per_process_memory_fraction(min(.9, ceiling/total))

    count = (cfg["warmup_steps"] + cfg["measurement_guard_steps"] + 4) * base["global_batch"]
    if count > workloads.CIFAR_ROWS:
        raise ValueError("The continuous data supply does not fit the verified CIFAR member")
    loader = CpuBatches(directory/"train.bin", count, base["microbatch"], trial["workers"])
    reserved = base["absolute_emergency_available_mib"] * MIB

    def step():
        if psutil.virtual_memory().available < reserved:
            raise MemoryError("Host RAM steady-window reserve")
        return _step(torch, model, loader, optimizer, base["gradient_accumulation"])

    try:
        model = workloads.build_model(trial["model"]).to("cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=.0001)
        warm_start = perf_counter()
        for _ in range(cfg["warmup_steps"]):
            step()
        warmup = perf_counter() - warm_start
        watched = list(model.parameters())[-2]
        original = watched.detach().clone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        cpu_before = controls.observe()
        with HostSampler(base["poll_seconds"], device["uuid"]) as sampler:
            before, at = time_ns(), perf_counter()
            while len(raw) < cfg["minimum_measured_steps"] or perf_counter() - at < cfg["minimum_measured_seconds"]:
                if len(raw) >= cfg["measurement_guard_steps"]:
                    raise RuntimeError("Minimum long-window duration was not reached within the step guard")
                raw.append(step())
            wall, after = perf_counter() - at, time_ns()
        cpu_after = controls.observe()
        difference = torch.linalg.vector_norm(watched.detach() - original).item()
    finally:
        loader.close()

    fields = {"steps":raw, "began_unix":before, "ended_unix":after, "wall":wall, "warmup":warmup, "started":started,
              "dataset":dataset, "affinity":affinity, "cpu_before":cpu_before, "cpu_after":cpu_after,
              "samples":sampler.export(), "delta":difference}
    design = {**base, "seed":trial["seed"] - trial["repeat"]}
    profile = _profile(trial, design, device, None, controls, fields, torch, numpy, psutil, torchvision)
    profile["evidence"]["collector_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    profile["binding"] = bind(profile).keys()
    validate(profile)
    return {"profile":profile, "warmup_steps":cfg["warmup_steps"], "measured_seconds":wall,
            "continuous_steps_available":count // base["global_batch"], "memory_samples":sampler.memory_points}


def _worker(request):
    task = json.loads(request.read_text(encoding="utf-8"))
    raw = []
    row = {"trial":task["trial"], "source_class":SCOPE, "status":"COMPLETE"}
    try:
        row.update(_measure(task, raw))
    except (OSError, MemoryError, RuntimeError, ValueError, ImportError) as exc:
        row.update({"status":"FAILED", "reason":type(exc).__name__,
                    "detail":traceback.format_exc().replace(str(Path.home()), "<home>")})
    row.update({"steps":raw, "blocks":blocks(raw, task["config"]["block_steps"])})
    write_json(request.parent/"result.json", row)


def collect(data, out, pilot):
    base = json.loads(BASE_DESIGN.read_text(encoding="utf-8"))
    cfg = json.loads(DESIGN.read_text(encoding="utf-8"))["gpu_extension"]
    for name in base["models"]:
        workloads.dataset_info(data, name)
    device = probe_gpu(0)
    scenarios = list(trials(cfg, base["models"]))
    if pilot:
        scenarios = [{**scenarios[0], "id":f"pilot-{scenarios[0]['id']}"}]
    out.mkdir(parents=True, exist_ok=True)
    with (out/"attempts.jsonl").open("x", encoding="utf-8", newline="\n") as attempts, gzip.open(
            out/"profiles.jsonl.gz", "xt", encoding="utf-8", newline="\n") as archive, TemporaryDirectory(
            prefix="hera-h27-window-") as temp:
        for trial in scenarios:
            folder = Path(temp)/trial["id"]
            folder.mkdir()
            request = folder/"request.json"
            write_json(request, {"base":base, "config":cfg, "device":device, "trial":trial, "data":str(data.resolve())})
            log = folder/"worker.log"
            status = "COLLECTOR_FAILED"
            with log.open("w", encoding="utf-8") as stream:
                try:
                    completed = subprocess.run([sys.executable, "-B", "-X", "utf8", "-m", MODULE, "--request", str(request)],
                                               stdout=stream, stderr=subprocess.STDOUT, check=False,
                                               timeout=cfg["timeout_seconds_per_attempt"], creationflags=subprocess.CREATE_NO_WINDOW)
                    return_code = completed.returncode
                except subprocess.TimeoutExpired:
                    return_code, status = None, "TIMEOUT"
            result = folder/"result.json"
            if result.is_file():
                row = json.loads(result.read_text(encoding="utf-8"))
                status = row["status"]
                archive.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                archive.flush()
            attempts.write(json.dumps({"trial":trial, "status":status, "return_code":return_code,
                                       "worker_log":sanitized_log(log,folder)})+"\n")
            attempts.flush()
            print(f"{trial['id']}: {status}", flush=True)
    return len(scenarios)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--request", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.request:
        _worker(args.request)
        return
    if not args.data or not args.out:
        parser.error("--data and --out are required")
    collect(args.data, args.out, args.pilot)


if __name__ == "__main__":
    main()
