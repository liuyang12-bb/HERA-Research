"""Run a frozen, repeated calibration matrix in independent training processes."""

import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from .profiles import stats, validate_profile
from .trainer import device_info


DEFAULT_MATRIX = Path(__file__).with_name("matrix.json")
WORKER = "experiments.hera.h2_4.calibration.trainer"
STAT_FIELDS = {
    "step_seconds": ("performance_prediction", "optimizer_step", "mean"),
    "step_p50_seconds": ("performance_prediction", "optimizer_step", "p50"),
    "step_p95_seconds": ("performance_prediction", "optimizer_step", "p95"),
    "warmup_seconds": ("performance_prediction", "warmup", None),
    "wall_seconds": ("performance_prediction", "end_to_end", None),
    "gpu_training_stream_seconds": ("performance_prediction", "gpu_training_stream", "mean"),
    "h2d_stream_seconds": ("performance_prediction", "h2d_stream", "mean"),
    "cpu_seconds": ("cpu_requirement", "cpu_time", None),
    "peak_cpu_cores": ("cpu_requirement", "cpu_peak_sampled", None),
    "throttled_seconds": ("cpu_requirement", "throttled_time", None),
    "throttled_events": ("cpu_requirement", "nr_throttled", None),
    "peak_tree_rss_bytes": ("host_memory_requirement", "process_tree_rss_peak_sampled", None),
    "peak_job_memory_bytes": ("host_memory_requirement", "job_memory_peak", None),
    "pinned_microbatch_bytes": ("host_memory_requirement", "pinned_input_microbatch_peak", None),
    "gpu_busy_percent": ("gpu_observation", "device_busy", "mean"),
    "gpu_allocated_bytes": ("gpu_observation", "peak_framework_allocated", None),
}


def summarize(config_name, profiles):
    records = [validate_profile(row) for row in profiles if row["configuration"] == config_name]
    groups = {}
    for row in records:
        phase = row["phase"]
        group = groups.setdefault(phase, [])
        if group and row["binding"] != group[0]["binding"]:
            raise ValueError("Cannot aggregate different workload/plan/placement bindings")
        group.append(row)
    summaries = {}
    for phase, group in groups.items():
        summary = {"n_successful_repeats": len(group), "binding": group[0]["binding"], "metrics_by_repeat": {}}
        for output_key, (category, name, field) in STAT_FIELDS.items():
            raw = [row[category][name]["value"] for row in group]
            summary["metrics_by_repeat"][output_key] = (
                stats([value[field] if field else value for value in raw]) if None not in raw else None
            )
        summaries[phase] = summary
    return summaries


def in_pair(first, second, solo_a, solo_b):
    for co, solo in ((first, solo_a), (second, solo_b)):
        for kind in ("workload", "execution_plan", "gpu_configuration"):
            if co[kind]["id"] != solo[kind]["id"]:
                raise ValueError("Concurrent vs solo inputs were not matched")
        for label in ("device_keys", "cpu_affinity", "resource_controls", "host_label", "driver_version"):
            if co["placement"][label] != solo["placement"][label]:
                raise ValueError("Concurrent vs solo control or device mismatch")
    if first["placement"]["device_keys"] != second["placement"]["device_keys"]:
        raise ValueError("This single-device calibration matrix expects time sharing")
    start = max(first["steady_wall_start_unix_ns"], second["steady_wall_start_unix_ns"])
    end = min(first["steady_wall_end_unix_ns"], second["steady_wall_end_unix_ns"])
    nseconds = lambda r: r["performance_prediction"]["end_to_end"]["value"]
    return {"repeat": first["repeat"], "configuration": [first["configuration"], second["configuration"]],
            "solo_wall_seconds": [nseconds(solo_a), nseconds(solo_b)],
            "concurrent_wall_seconds": [nseconds(first), nseconds(second)],
            "solo_sequential_sum_seconds": nseconds(solo_a) + nseconds(solo_b),
            "concurrent_makespan_seconds": (max(first["steady_wall_end_unix_ns"], second["steady_wall_end_unix_ns"])
                                           - min(first["steady_wall_start_unix_ns"], second["steady_wall_start_unix_ns"])) / 1e9,
            "observed_overlap_seconds": max(0, end - start) / 1e9}


def _command(args, out, name, repeat, run_id, barrier):
    command = [sys.executable, "-B", "-X", "utf8", "-m", WORKER, "--matrix", str(args.matrix),
               "--data", str(args.data), "--out", str(out), "--config", name, "--repeat", str(repeat),
               "--run-id", run_id, "--gpu", str(args.gpu), "--host-label", args.host_label]
    if barrier:
        command += ["--barrier", str(barrier), "--group", args.group_label]
    if args.cgroup_root:
        command += ["--cgroup-root", str(args.cgroup_root)]
    return command


def _stop(process):
    if process.poll() is not None:
        return
    import psutil
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = ()
    for child in reversed(children):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    process.terminate()
    try:
        process.wait(5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _classify(log, timed_out):
    if timed_out:
        return "RUN_TIMEOUT"
    message = log.read_text(encoding="utf-8", errors="replace").lower()
    for marker, reason in (("out of memory", "OUT_OF_MEMORY"), ("winerror 1455", "JOB_OR_SYSTEM_COMMIT_LIMIT"),
                           ("did not read back", "CONTROL_READBACK_FAILED"),
                           ("assignprocesstojobobject", "CONTROL_ASSIGNMENT_FAILED"),
                           ("cannot run this cupy cuda", "CUDA_UNAVAILABLE")):
        if marker in message:
            return reason
    return "TRAINER_EXITED_WITHOUT_PROFILE"


def _run_group(args, matrix, names, repeat, work):
    concurrent = len(names) > 1
    stage = "CONCURRENT" if concurrent else "SOLO"
    slug = f"{stage.lower()}-{repeat}-{'-'.join(names)}"
    barrier = work / slug if concurrent else None
    if barrier:
        barrier.mkdir()
    args.group_label = "+".join(names)
    launched = []
    timeout = perf_counter() + matrix["run_timeout_seconds"]
    timed_out = False
    with ExitStack() as stack:
        try:
            for name in names:
                run_id = f"{stage.lower()}-{name}-r{repeat:02d}"
                out, log = work / f"{run_id}.json", work / f"{run_id}.log"
                stream = stack.enter_context(log.open("w", encoding="utf-8"))
                process = subprocess.Popen(_command(args, out, name, repeat, run_id, barrier),
                                           stdout=stream, stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0)
                launched.append((name, out, log, process))
            while any(process.poll() is None for *_, process in launched):
                if barrier and all((barrier / f"{name}.ready").exists() for name in names):
                    (barrier / "go").touch()
                    barrier = None
                if any(process.poll() not in (None, 0) for *_, process in launched):
                    break
                if perf_counter() >= timeout:
                    timed_out = True
                    break
                sleep(.025)
        finally:
            for *_, process in launched:
                _stop(process)
    profiles, failures = [], []
    for name, out, log, process in launched:
        if process.returncode == 0 and out.is_file():
            profiles.append(validate_profile(json.loads(out.read_text(encoding="utf-8"))))
        else:
            failures.append({"configuration": name, "repeat": repeat, "phase": stage,
                             "status": _classify(log, timed_out), "return_code": process.returncode})
            if args.private_logs:
                (args.private_logs / log.name).write_bytes(log.read_bytes())
    return profiles, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--host-label", required=True, help="Pseudonymous physical host label")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cgroup-root", type=Path)
    parser.add_argument("--private-logs", type=Path)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", args.host_label):
        raise ValueError("Use a short pseudonymous host label")
    args.matrix, args.data = args.matrix.resolve(), args.data.resolve()
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    groups = matrix["concurrent_groups"]
    for name in matrix["configs"]:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,50}", name):
            raise ValueError("Invalid configuration identifier")
    if any(len(group) != 2 or len(set(group)) != 2 or not set(group) <= matrix["configs"].keys() for group in groups):
        raise ValueError("Each concurrent group must name two distinct configurations")
    device = device_info(args.gpu)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.private_logs:
        args.private_logs.mkdir(parents=True, exist_ok=True)
    rows, failures, comparisons = [], [], []
    with TemporaryDirectory(prefix="hera-h2-4-") as tmp:
        work = Path(tmp)
        # Block by repeat and alternate configuration order to reduce monotonic thermal/order bias.
        for repeat in range(matrix["repeats"]):
            names = list(matrix["configs"])
            if repeat % 2:
                names.reverse()
            for group in [*([name] for name in names), *groups]:
                ran, rejected = _run_group(args, matrix, group, repeat, work)
                rows.extend(ran)
                failures.extend(rejected)
                print(f"repeat {repeat} {' + '.join(group)}: {len(ran)} complete, {len(rejected)} unavailable", flush=True)
                if len(group) == 2 and len(ran) == 2:
                    solos = [next((row for row in rows if row["configuration"] == profile["configuration"]
                                   and row["phase"] == "SOLO" and row["repeat"] == repeat), None) for profile in ran]
                    if all(solos):
                        comparisons.append(in_pair(*ran, *solos))
    with gzip.open(args.out / "profiles.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    summary = {"source_class": "MEASURED_TRAINING", "gpu_sku": device["sku"], "records": len(rows),
               "failed": failures, "matrix_expected_repeats": matrix["repeats"],
               "expected_records": matrix["repeats"] * (len(matrix["configs"]) + sum(map(len, groups))),
               "configs": {name: summarize(name, rows) for name in matrix["configs"]},
               "concurrency": comparisons,
               "concurrent_makespan_seconds": stats([x["concurrent_makespan_seconds"] for x in comparisons])}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8", newline="\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
