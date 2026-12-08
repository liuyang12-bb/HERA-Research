"""Supplemental real dual-model calibration with one CUDA context and a fixed RAM reserve."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter, thread_time, time_ns
import traceback

from experiments.hera.h2_4.calibration.collect import _stop
from experiments.hera.h2_4.calibration.limits import WindowsControls
from experiments.hera.h2_5 import workloads
from experiments.hera.h2_5.collect import sanitized_log, write_json
from experiments.hera.h2_5.profiles import stamp
from experiments.hera.h2_5.trainer import probe_gpu

from .collect import DESIGN, _wait, process
from .pressure import MIB
from .worker import CpuBatches, HostSampler, _step


SUPPLEMENT = Path(__file__).with_name("shared_context_design.json")
SCOPE = "MEASURED_TRAINING_SHARED_CUDA_CONTEXT"
PKG = "experiments.hera.h2_6.shared_context"


def schedule(spec, repeat):
    order = list(spec["conditions"])
    random.Random(spec["seed"] + repeat).shuffle(order)
    return order


def _trainer(torch, model, loader, optimizer, stream, base, release, ready, abort, reserve, raw):
    import psutil

    with torch.cuda.stream(stream):
        try:
            for _ in range(base["warmup_steps"]):
                if psutil.virtual_memory().available < reserve:
                    raise MemoryError("Shared-context warmup reached the RAM safety reserve")
                _step(torch, model, loader, optimizer, base["gradient_accumulation"])
        finally:
            ready.set()
        if not release.wait(base["phase_timeout_seconds"]):
            raise TimeoutError("Shared-context GPU trainers never entered the timed window")
        started = time_ns()
        began = perf_counter()
        cpu = thread_time()
        for _ in range(base["measured_steps"]):
            if abort.is_file() or psutil.virtual_memory().available < reserve:
                raise MemoryError("Shared-context measurement reached the RAM safety reserve")
            raw.append(_step(torch, model, loader, optimizer, base["gradient_accumulation"]))
        return {
            "steady_start_unix_ns": started, "steady_end_unix_ns": time_ns(),
            "steady_wall_seconds": perf_counter() - began,
            "trainer_thread_cpu_seconds": thread_time() - cpu,
        }


def _case(torch, psutil, task, condition, folder, affinity):
    base, spec = task["base"], task["supplement"]
    device = task["device"]
    timeout = base["phase_timeout_seconds"]
    reserve = spec["minimum_available_mib"] * MIB
    companion_path = folder / "companion.json"
    log_path = folder / "companion.log"
    helper_settings = {**condition, "affinity": affinity, "minimum_mib": spec["minimum_available_mib"],
                       "maximum_mib": base["max_ballast_mib"], "timeout": timeout}
    helper_spec = folder / "companion-request.json"
    write_json(helper_spec, helper_settings)
    raws = {name: [] for name in base["models"]}
    loaders, prepared = [], []
    release = Event()
    companion = None
    sampler = None
    rows = {}
    failure = None
    begin = stamp()
    aggregated = {}
    try:
        if psutil.virtual_memory().available < reserve + condition["ram_mib"] * MIB:
            raise MemoryError("Shared-context available bytes are below reserve plus ballast")
        with log_path.open("w", encoding="utf-8") as stream:
            companion = process("pressure", helper_spec, stream)
            _wait(lambda: (folder / "companion.ready").is_file(), [companion], timeout, "shared-context ballast")
            torch.cuda.reset_peak_memory_stats()
            for name in base["models"]:
                torch.manual_seed(spec["seed"] + task["repeat"])
                st = torch.cuda.Stream()
                with torch.cuda.stream(st):
                    model = workloads.build_model(name).to("cuda")
                    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=.0001)
                count = (base["warmup_steps"] + base["measured_steps"]) * base["global_batch"]
                loader = CpuBatches(Path(task["data"]) / "train.bin", count, base["microbatch"], base["C"]["workers"])
                loaders.append(loader)
                prepared.append((name, model, opt, st, loader, Event()))
            torch.cuda.synchronize()
            with ThreadPoolExecutor(max_workers=len(prepared)) as group:
                jobs = {name: group.submit(_trainer, torch, model, loader, opt, st, base, release,
                                           ready, folder / "pressure.abort", reserve, raws[name])
                        for name, model, opt, st, loader, ready in prepared}
                try:
                    _wait(lambda: all(p[-1].is_set() for p in prepared), [], timeout, "shared-context warmup")
                    with HostSampler(base["poll_seconds"], device["uuid"]) as sampler:
                        (folder / "steady.go").touch()
                        release.set()
                        for name, future in jobs.items():
                            rows[name] = future.result(timeout=timeout)
                finally:
                    release.set()
                    (folder / "done").touch()
            companion.wait(timeout=5)
            if companion.returncode != 0:
                raise RuntimeError("Shared-context pressure companion did not finish successfully")
            exposure = json.loads(companion_path.read_text(encoding="utf-8"))
            ballast = exposure["ballast"]
            if (ballast["page_count_written"] * ballast["page_size_bytes"] != condition["ram_mib"] * MIB or
                    condition["cpu_threads"] and exposure["cpu_seconds"] <= 0):
                raise RuntimeError("Shared-context pressure exposure was not confirmed")
            aggregated = {"vram_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                          "vram_reserved_peak_bytes": torch.cuda.max_memory_reserved()}
    except (MemoryError, OSError, RuntimeError, ValueError, IndexError, subprocess.TimeoutExpired):
        failure = traceback.format_exc().replace(str(folder),"<case>").replace(
            str(Path(__file__).resolve().parents[3]),"<repository>").replace(sys.base_prefix,"<python>")
    finally:
        release.set()
        if companion and companion.poll() is None:
            (folder / "done").touch()
            _stop(companion)
        for loader in loaders:
            loader.close()
    return {
        "source_class": SCOPE, "condition": condition, "repeat": task["repeat"], "seed": spec["seed"] + task["repeat"],
        "began_at": begin, "ended_at": stamp(), "status": "COMPLETE" if failure is None else "FAILED",
        "failure": failure, "pressure_worker_log": sanitized_log(log_path,folder) if log_path.exists() else None,
        "companion": (json.loads(companion_path.read_text(encoding="utf-8")) if companion_path.is_file() else None),
        "shared": {**aggregated, "memory_samples": sampler.memory_points if sampler else [],
                   "device_samples": sampler.export() if sampler else []},
        "models": {name: {**rows.get(name, {}), "steps": raw} for name, raw in raws.items()},
    }


def _repeat(request):
    import os
    import platform
    import psutil

    task = json.loads(request.read_text(encoding="utf-8"))
    device, base, spec = (task[key] for key in ("device", "base", "supplement"))
    dataset={name:workloads.dataset_info(Path(task["data"]),name) for name in base["models"]}
    os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    import torch
    import torchvision

    controls = WindowsControls(spec["cpu_quota_bp"], spec["commit_mib"] * MIB)
    current = psutil.Process()
    affinity = sorted(current.cpu_affinity())[:base["affinity_logical_cpus"]]
    current.cpu_affinity(affinity)
    if psutil.virtual_memory().available < spec["minimum_available_mib"] * MIB:
        raise MemoryError("Shared-context CUDA initialization reached the RAM safety reserve")
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!=device["sku"]:
        raise RuntimeError("Selected GPU identity is unavailable")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    allocator = base["allocator_guard_mib"] * MIB
    if free < allocator:
        raise MemoryError("Shared-context GPU allocator guard cannot be reserved")
    torch.cuda.set_per_process_memory_fraction(allocator/total)

    order = [spec["conditions"][0]] if task["pilot"] else schedule(spec,task["repeat"])
    with (request.parent/"cases.jsonl").open("x", encoding="utf-8",newline="\n") as journal:
        for index, condition in enumerate(order):
            folder = request.parent/f"case-{index}"
            folder.mkdir()
            before = controls.observe()
            result = _case(torch,psutil,task,condition,folder,affinity)
            after = controls.observe()
            result.update({
                "order": index, "pilot": task["pilot"], "controls": controls.controls,
                "environment": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                                "os": platform.version(), "affinity": affinity, "gpu": device},
                "dataset": dataset,
                "collector_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "job_accounting_before": before, "job_accounting_after": after,
            })
            journal.write(json.dumps(result,allow_nan=False)+"\n")
            journal.flush()
            gc.collect()
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--request",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args(argv)
    if args.request:
        _repeat(args.request)
        return
    if not args.data or not args.out:
        parser.error("--data and --out are required")
    base = json.loads(DESIGN.read_text(encoding="utf-8"))
    spec = json.loads(SUPPLEMENT.read_text(encoding="utf-8"))
    device = probe_gpu(0)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"cohorts.jsonl").open("x", encoding="utf-8",newline="\n") as archive, (
            args.out/"repeat_logs.jsonl").open("x",encoding="utf-8",newline="\n") as logs, TemporaryDirectory(
            prefix="hera-h26-shared-") as temp:
        for repeat in range(1 if args.pilot else spec["repeats"]):
            folder = Path(temp) / f"repeat-{repeat}"
            folder.mkdir()
            request = folder/"request.json"
            write_json(request,{"device":device,"base":base,"supplement":spec,"data":str(args.data.resolve()),
                                "repeat":repeat,"pilot":args.pilot})
            with (folder/"repeat.log").open("w", encoding="utf-8") as stdout:
                proc = subprocess.Popen([sys.executable,"-B","-X","utf8","-m",PKG,"--request",str(request)],
                                        stdout=stdout,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    proc.wait(timeout=base["phase_timeout_seconds"]*3)
                except subprocess.TimeoutExpired:
                    _stop(proc)
            capture = folder/"cases.jsonl"
            rows = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()] if capture.exists() else []
            captured={row["condition"]["name"] for row in rows}
            planned=[spec["conditions"][0]] if args.pilot else schedule(spec,repeat)
            for index,condition in enumerate(planned):
                if condition["name"] not in captured:
                    rows.append({"source_class":SCOPE,"repeat":repeat,"order":index,"condition":condition,
                                 "status":"NOT_CAPTURED","pilot":args.pilot,"failure":"See repeat exit log"})
            for row in rows:
                archive.write(json.dumps(row,allow_nan=False)+"\n")
            archive.flush()
            logs.write(json.dumps({"repeat":repeat,"return_code":proc.returncode,"captured_cases":len(captured),
                                   "output":sanitized_log(folder/"repeat.log",folder)})+"\n")
            logs.flush()
            print(f"Shared-context repeat {repeat}: {sum(row['status']=='COMPLETE' for row in rows)}/{len(rows)} complete",
                  flush=True)


if __name__=="__main__":
    main()
