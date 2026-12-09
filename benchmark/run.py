"""CPU-only H2.9.1 replay, one native simulator per child process."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from adapters.budget import BUDGET_MODES
from benchmark.fixture import DEFAULT_CONFIG, ROOT, load


CASES = {
    "arena-native": ("adapters.arena", "ArenaAdapter", "native"),
    "sia-native": ("adapters.sia", "SiaAdapter", "native"),
    "gavel-native": ("adapters.gavel", "GavelAdapter", "native"),
    "gavel-common": ("adapters.gavel", "GavelAdapter", "common"),
    "hera-common": ("adapters.hera", "HeraAdapter", "common"),
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False,
                               default=numeric_scalar) + "\n", encoding="utf-8")


def numeric_scalar(value):
    # NumPy scalars exposed by native APIs.
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Unsupported native result type: {type(value).__name__}")


def run_case(case, config_path, out, *, budget_mode=None):
    if case == "arena-stock":
        from adapters.arena import stock_smoke
        write(out, stock_smoke())
        return
    config, cluster, jobs = load(config_path)
    if budget_mode is not None:
        config["hera_budget_mode"] = budget_mode
    module, name, mode = CASES[case]
    adapter = getattr(importlib.import_module(module), name)()
    adapter.initialize_cluster(cluster, config, mode)
    for job in jobs:
        adapter.submit_job(job)
    result = adapter.schedule()
    if adapter.get_scheduler_metrics() != result.metrics or adapter.get_allocation() != result.allocation:
        raise RuntimeError("Adapter lifecycle getters disagree with the replay")
    confirmed = [key for key in adapter.jobs if adapter.release_job(key)]
    if len(confirmed) != result.metrics["completed_jobs"].value:
        raise RuntimeError("A completed job did not release its allocation")
    result.metadata["native_release_confirmations"] = confirmed
    result.metadata["trace_sha256"] = sha256(config_path.read_bytes()).hexdigest()
    result.metadata["workload_order"] = [[j.job_id.value, j.arrival_time.value] for j in jobs]
    result.metadata["gpu_budget"] = list(cluster.homogeneous_shape(adapter.system))
    write(out, asdict(result))


def omit_host_clock(value):
    if isinstance(value, list):
        return [omit_host_clock(item) for item in value]
    if isinstance(value, dict):
        return {key: omit_host_clock(item) for key, item in value.items()
                if key not in {"scheduler_wall_time", "scheduler_cpu_time"}
                and not key.endswith("_ns")}
    return value


def run_suite(config, out, *, budget_mode=None):
    config = config.resolve()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    _, cluster, jobs = load(config)
    config_hash = sha256(config.read_bytes()).hexdigest()
    write(out / "input_projection.json", {"schema_version": 1, "cluster": asdict(cluster),
                                          "jobs": [asdict(job) for job in jobs],
                                          "config_sha256": config_hash})
    manifest = {}
    problems = []
    for case in (*CASES, "arena-stock"):
        attempts = []
        output = None
        for name in ("primary", "repeat"):
            base = out / name / case
            base.parent.mkdir(parents=True, exist_ok=True)
            output = base.with_suffix(".json")
            log = base.with_suffix(".log")
            cmd = [sys.executable, "-m", "benchmark.run", "--case", case,
                   "--config", str(config), "--out", str(output)]
            if budget_mode is not None:
                cmd.extend(("--budget-mode", budget_mode))
            print(f"{name} {case}", flush=True)
            with log.open("w", encoding="utf-8", newline="\n") as stream:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=180)
            attempts.append(json.loads(output.read_text(encoding="utf-8")))
        first, second = map(omit_host_clock, attempts)
        compare = attempts[0].get("metadata", {}).get("budget_mode") != "bounded"
        manifest[case] = {"repeated_semantics_equal": first == second if compare else None,
                          "primary_sha256": sha256((out / "primary" / output.name).read_bytes()).hexdigest(),
                          "repeat_sha256": sha256(output.read_bytes()).hexdigest()}
        if "metrics" in attempts[0]:
            manifest[case]["metrics"] = attempts[0]["metrics"]
            manifest[case]["termination"] = attempts[0]["metadata"]["termination"]
            for attempt in attempts:
                if attempt["metadata"]["trace_sha256"] != config_hash:
                    problems.append(f"{case}: input changed during replay")
                if len(attempt["metadata"]["native_release_confirmations"]) != len(jobs) or attempt["allocation"]:
                    problems.append(f"{case}: submitted set did not drain")
        if compare and not manifest[case]["repeated_semantics_equal"]:
            problems.append(f"{case}: repeated native outcomes differed")
    write(out / "summary.json", manifest)
    if problems:
        raise RuntimeError("; ".join(problems))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, "arena-stock"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--budget-mode", choices=BUDGET_MODES)
    args = parser.parse_args(argv)
    if args.case is None:
        run_suite(args.config, args.out, budget_mode=args.budget_mode)
    else:
        run_case(args.case, args.config.resolve(), args.out.resolve(), budget_mode=args.budget_mode)


if __name__ == "__main__":
    main()
