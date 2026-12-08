"""Small real MNIST training workload family with identity-bound telemetry."""

import argparse
import csv
import ctypes
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
from threading import Event, Thread
from time import perf_counter, sleep, time_ns

from .cuda_training import CUDA_SOURCE, Loader, Trainer, cuda_backend
from .limits import configured_controls
from .profiles import FORMAT_VERSION, hardware_key, identified, metric, stats, utc_timestamp, validate_profile


def device_info(index):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=name,uuid,driver_version,memory.total",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, check=True)
    record, = list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    name, uuid, driver, mib = record
    return {"sku": name, "uuid": uuid, "driver": driver, "physical_memory_bytes": int(mib) * 2**20}


def load_mnist(directory, spec):
    import numpy as np
    contents = {}
    for name, sha in spec["sha256"].items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"MNIST dataset digest mismatch: {name}")
        contents[name] = gzip.decompress(raw)
    images = contents["train-images-idx3-ubyte.gz"]
    labels = contents["train-labels-idx1-ubyte.gz"]
    magic, count, height, width = struct.unpack_from(">IIII", images)
    label_magic, label_count = struct.unpack_from(">II", labels)
    if (magic, label_magic, count) != (2051, 2049, label_count) or len(images) != 16 + count * height * width:
        raise ValueError("Inconsistent MNIST image or label header")
    if len(labels) != 8 + count:
        raise ValueError("Inconsistent MNIST label length")
    return (np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, height, width),
            np.frombuffer(labels, dtype=np.uint8, offset=8))


class Nvml:
    class Utilization(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    def __init__(self, uuid):
        self.dll = None
        try:
            lib = ctypes.WinDLL("nvml.dll") if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
            handle = ctypes.c_void_p()
            lib.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(self.Utilization)]
            if lib.nvmlInit_v2() == 0:
                if lib.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"), ctypes.byref(handle)) == 0:
                    self.dll, self.handle = lib, handle
                else:
                    lib.nvmlShutdown()
        except (OSError, AttributeError):
            pass

    def utilization(self):
        value = self.Utilization()
        if self.dll and self.dll.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(value)) == 0:
            return value.gpu
        return None

    def close(self):
        if self.dll:
            self.dll.nvmlShutdown()


class Sampler:
    def __init__(self, interval, uuid):
        import psutil
        self.psutil = psutil
        self.main = psutil.Process()
        self.interval = interval
        self.nvml = Nvml(uuid)
        self.samples = []
        self.stop = Event()
        self.thread = Thread(target=self._loop, daemon=True)
        self.origin = perf_counter()

    def _point(self):
        processes = [self.main, *self.main.children(recursive=True)]
        counters, rss = {}, {}
        for p in processes:
            try:
                t = p.cpu_times()
                counters[p.pid] = t.user + t.system
                rss[p.pid] = p.memory_info().rss
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                continue
        now = perf_counter() - self.origin
        cores = None
        if self.samples and now > self.samples[-1][0]:
            then, older, *_ = self.samples[-1]
            cores = sum(max(0, counters[k] - older[k]) for k in counters.keys() & older.keys()) / (now - then)
        self.samples.append((now, counters, rss.get(self.main.pid), sum(rss.values()) if rss else None,
                             cores, self.nvml.utilization()))

    def _loop(self):
        while not self.stop.wait(self.interval):
            self._point()

    def __enter__(self):
        self._point()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        try:
            self._point()
        finally:
            self.nvml.close()

    def export(self):
        return [{"offset_seconds": row[0], "trainer_rss_bytes": row[2], "process_tree_rss_bytes": row[3],
                 "interval_cpu_cores": row[4], "device_gpu_busy_percent": row[5]} for row in self.samples]


def _barrier(path, member, timeout):
    if path is None:
        return
    (path / f"{member}.ready").touch()
    deadline = perf_counter() + timeout
    while not (path / "go").is_file():
        if perf_counter() >= deadline:
            raise TimeoutError("Concurrent training group did not reach start barrier")
        sleep(.01)


def _metrics(samples, raw_steps, limit, begin, end, timing, workers, model):
    def peaks(name):
        return max((sample[name] for sample in samples if sample[name] is not None), default=None)

    def delta(name):
        return end[name] - begin[name] if end[name] is not None and begin[name] is not None else None

    gpu_busy = [point["device_gpu_busy_percent"] for point in samples if point["device_gpu_busy_percent"] is not None]
    scope = end["scope"]
    return {
        "cpu_requirement": {
            "quota": metric(limit["cpu_value"], limit["cpu_unit"], scope, "Configured control read-back"),
            "cpu_time": metric(delta("cpu_seconds"), "cpu_seconds", scope, "Steady window accounting delta"),
            "cpu_peak_sampled": metric(peaks("interval_cpu_cores"), "cpu_cores", "PROCESS_TREE", "Sampled CPU time per wall second"),
            "nr_throttled": metric(delta("throttled_events"), "events", scope, "Steady window accounting delta"),
            "throttled_time": metric(delta("throttled_seconds"), "seconds", scope, "Steady window accounting delta"),
            "dataloader_workers": metric(workers, "workers", "EXECUTION_PLAN", "Bounded threaded data loader configuration"),
        },
        "host_memory_requirement": {
            "limit": metric(limit["memory_limit_bytes"], "bytes", scope, limit["memory_kind"],
                            reason="No explicit cap in this job configuration"),
            "trainer_rss_peak_sampled": metric(peaks("trainer_rss_bytes"), "bytes", "TRAINER_PROCESS", "psutil RSS samples"),
            "process_tree_rss_peak_sampled": metric(peaks("process_tree_rss_bytes"), "bytes", "PROCESS_TREE", "Sum of RSS samples; can double-count shared pages"),
            "job_memory_peak": metric(end["limit_memory_peak"], "bytes", scope, end["memory_accounting"]),
            "numa_distribution": metric(end["numa_bytes"], "bytes", scope, "End-of-window memory.numa_stat"),
            "pinned_memory_total": metric(None, "bytes", "PROCESS_TREE", "Runtime and OS-wide pinned total",
                                          reason="Total across workers, prefetch queues and runtime is unavailable"),
            "pinned_input_microbatch_peak": metric(max(r["one_pinned_microbatch_bytes"] for r in raw_steps), "bytes",
                                                   "OBSERVED_MICROBATCH", "Sum of explicitly pinned feature and label buffers per microbatch"),
        },
        "gpu_observation": {
            "peak_framework_allocated": metric(model.peak_allocated, "bytes", "TRAINER_CUDA_ALLOCATOR", "CuPy allocator tracked at synchronized optimizer steps"),
            "peak_framework_reserved": metric(model.peak_reserved, "bytes", "TRAINER_CUDA_ALLOCATOR", "CuPy allocator tracked at synchronized optimizer steps"),
            "device_busy": metric(stats(gpu_busy), "percent", "WHOLE_GPU_DEVICE", "NVML instantaneous window samples"),
        },
        "performance_prediction": {
            "warmup": metric(timing["warmup"], "seconds", "TRAINER_PROCESS", "Synchronized warmup steps"),
            "end_to_end": metric(timing["wall"], "seconds", "TRAINER_PROCESS", "Steady synchronized wall time"),
            "optimizer_step": metric(stats([r["step_seconds"] for r in raw_steps]), "seconds_per_optimizer_step",
                                     "TRAINER_PROCESS", "Synchronized wall; includes loader, H2D, backward and optimizer"),
            "gpu_training_stream": metric(stats([r["gpu_training_stream_seconds"] for r in raw_steps]),
                                          "seconds_per_optimizer_step", "TRAINER_CUDA_STREAM", "CUDA event intervals"),
            "h2d_stream": metric(stats([r["h2d_stream_seconds"] for r in raw_steps]),
                                 "seconds_per_optimizer_step", "TRAINER_CUDA_STREAM", "CUDA event intervals"),
        },
    }


def train(args):
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    config = matrix["configs"][args.config]
    controls = configured_controls(config, matrix["cpu_controls"], args.run_id, args.cgroup_root)
    device = device_info(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    with cuda_backend(args.out.parent / "cuda-cache") as cp:
        _train_cuda(args, matrix, config, controls, device, cp)


def _train_cuda(args, matrix, config, controls, device, cp):
    import psutil

    if cp.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("Selected GPU cannot run this CuPy CUDA build")
    properties = cp.cuda.runtime.getDeviceProperties(0)
    if properties["name"].decode("utf-8") != device["sku"]:
        raise RuntimeError("CUDA visible GPU does not match NVIDIA inventory")
    seed = matrix["seed"] + args.repeat
    global_batch, microbatch = matrix["global_batch"], config["microbatch"]
    if not global_batch or not microbatch or global_batch % microbatch:
        raise ValueError("Microbatch must exactly divide global batch")
    accumulation = global_batch // microbatch
    generated_at = utc_timestamp()
    pixels, labels = load_mnist(args.data, matrix["dataset"])
    samples = (matrix["warmup_steps"] + matrix["measured_steps"]) * global_batch
    loader = Loader(pixels, labels, config["workload"], microbatch, config["workers"], samples)
    model = Trainer(cp, loader, global_batch, seed, config["pin_memory"])
    try:
        start_warmup = perf_counter()
        for _ in range(matrix["warmup_steps"]):
            model.step()
        warmup = perf_counter() - start_warmup
        model.peak_allocated = model.peak_reserved = 0
        _barrier(args.barrier, args.config, matrix["run_timeout_seconds"])
        before = controls.observe()
        with Sampler(matrix["sample_interval_seconds"], device["uuid"]) as sampler:
            at, started = time_ns(), perf_counter()
            values = [model.step() for _ in range(matrix["measured_steps"])]
            wall, finish = perf_counter() - started, time_ns()
        after = controls.observe()
    finally:
        loader.close()

    workload = identified("workload", {"variant": config["workload"], "dataset": matrix["dataset"],
                                       "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes() + CUDA_SOURCE.encode()
                                                                        + Path(__file__).with_name("cuda_training.py").read_bytes()).hexdigest(),
                                       "dtype": "float32", "task": "supervised_10_class_training"})
    gpu = identified("gpu_configuration", {"sku": device["sku"], "count": 1,
                                           "memory_bytes_per_device": device["physical_memory_bytes"]})
    plan = identified("execution_plan", {
        "workload_id": workload["id"], "gpu_configuration_id": gpu["id"],
        "global_batch": global_batch, "microbatch": microbatch, "accumulation_steps": accumulation,
        "optimizer": "SGD(lr=0.02,momentum=0.9)", "parallelism": "SINGLE_DEVICE",
        "dataloader_workers": config["workers"], "pin_memory": config["pin_memory"],
        "loader_implementation": "bounded_prefetch_thread_pool", "seed_policy": "matrix_seed_plus_repeat",
        "training_backend": "CuPy NVRTC CUDA softmax SGD", "framework_version": cp.__version__,
        "cuda_runtime_version": str(cp.cuda.runtime.runtimeGetVersion()),
    })
    try:
        affinity = psutil.Process().cpu_affinity()
    except (AttributeError, psutil.Error, NotImplementedError):
        affinity = None
    placement = identified("placement", {
        "host_label": args.host_label, "device_keys": [hardware_key(device["uuid"])],
        "gpu_configuration_id": gpu["id"], "cpu_affinity": affinity, "resource_controls": controls.controls,
        "concurrent_group": args.group, "driver_version": device["driver"],
    })
    run = {
        "schema_version": FORMAT_VERSION, "source_class": "MEASURED_TRAINING", "configuration": args.config,
        "repeat": args.repeat, "run_id": args.run_id, "seed": seed, "phase": "CONCURRENT" if args.barrier else "SOLO",
        "evidence_source": {"source_class": "MEASURED_TRAINING", "started_at_utc": generated_at,
                            "finished_at_utc": utc_timestamp(), "collector": "hera-h2.4-mnist-v1",
                            "os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
                            "cpu_logical_processors": os.cpu_count(), "memory_total_bytes": psutil.virtual_memory().total,
                            "python": platform.python_version(), "framework_version": cp.__version__,
                            "cpu_identifier": platform.processor() or None, "driver_version": device["driver"]},
        "workload": workload, "gpu_configuration": gpu, "execution_plan": plan, "placement": placement,
        "binding": {"workload_id": workload["id"], "plan_id": plan["id"], "placement_id": placement["id"]},
        "steady_wall_start_unix_ns": at, "steady_wall_end_unix_ns": finish, "steps": values, "samples": sampler.export(),
    }
    run.update(_metrics(run["samples"], values, controls.controls, before, after,
                        {"warmup": warmup, "wall": wall}, config["workers"], model))
    validate_profile(run)
    args.out.write_text(json.dumps(run, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("config", "run-id", "host-label"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--barrier", type=Path)
    parser.add_argument("--group")
    parser.add_argument("--cgroup-root", type=Path)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
