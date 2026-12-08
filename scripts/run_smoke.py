"""Run Arena's original simulator with a small, audited Philly trace subset."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_inventory import PROFILE, PROFILE_SHA256, ROOT, UPSTREAM, load_verified_profile


POLICIES = ("fcfs", "sia", "gavel", "crius")
TRACE_NAME = "simulate_trace_philly.csv"
CLUSTER = [{"a40": {"node_num": 2}, "a10": {"node_num": 1}}]
JOB_COUNT = 2
MAX_ROUNDS = 1000
TIMEOUT_SECONDS = 120
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "MPLBACKEND": "Agg",
    "MPLCONFIGDIR": str(ROOT / "environment" / "arena" / "matplotlib-cache"),
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def configure_process():
    for variable in list(os.environ):
        if variable.startswith("CRIUS_") or variable in {"DOWNGRADE_MAX_DEPTH", "SCHED_POLICY"}:
            del os.environ[variable]
    os.environ.update(CPU_ENV)
    sys.path.insert(0, str(UPSTREAM))


def prepare_inputs(out):
    profile, _ = load_verified_profile()
    from db_querier import DatabaseQuerier, QueryConfigs
    from macro.macro_def import SCHEDULING_INTERVAL
    from resources.hardware_specs import NODE_CAPACITY

    os.environ["CRIUS_PROF_DB_PATH"] = str(PROFILE)
    os.environ["SCHED_POLICY"] = "gavel"
    querier = DatabaseQuerier()
    source = UPSTREAM / "traces" / TRACE_NAME
    picks = []
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            gpu_type, count = row["gpu_type"], int(row["num_gpu"])
            if gpu_type not in CLUSTER[0] or count not in (1, 2):
                continue
            model, size = row["model_name"].split("__")
            batch = int(row["batch_size"])
            key = f"{model}_{size}_{batch}"
            placement = f"1_{gpu_type}_1_n_{count}_d"
            entry = profile["optimal"].get(key, {}).get(placement)
            if entry is None or not 0 < entry <= SCHEDULING_INTERVAL:
                continue
            query = QueryConfigs(1, count, gpu_type, model, size, batch, only_dp=True)
            if not querier.query_db(query)[0]:
                continue
            picks.append((reader.line_num, row))
            if len(picks) == JOB_COUNT:
                break
    if len(picks) != JOB_COUNT:
        raise RuntimeError(f"Expected {JOB_COUNT} eligible trace rows, got {len(picks)}")

    trace_dir = out / "trace"
    trace_dir.mkdir()
    subset = trace_dir / TRACE_NAME
    with subset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(row for _, row in picks)
    resources = out / "resources"
    resources.mkdir()
    write_json(resources / "sim_cluster_spec.json", CLUSTER)

    config = {
        "upstream_commit": "87b09e9109158e351803a940ef089b75d581485a",
        "python_executable": sys.executable,
        "python_version": sys.version,
        "profile_sha256": PROFILE_SHA256,
        "trace_type": "philly",
        "source_trace": str(source.relative_to(ROOT).as_posix()),
        "source_trace_sha256": sha256(source.read_bytes()).hexdigest(),
        "subset_trace_sha256": sha256(subset.read_bytes()).hexdigest(),
        "selection": (
            "First two rows in original file order requesting 1 or 2 A40/A10 GPUs, "
            "with a positive exact optimal profile within one round and a feasible upstream DP query in Gavel mode. "
            "CSV field values are copied unchanged."
        ),
        "rows": [{"source_line_including_header": number, **row} for number, row in picks],
        "cluster": CLUSTER,
        "simulated_gpus": {
            gpu: params["node_num"] * NODE_CAPACITY[gpu] for gpu, params in CLUSTER[0].items()
        },
        "simulation": {
            "round_seconds": SCHEDULING_INTERVAL,
            "max_rounds": MAX_ROUNDS,
            "timeout_wall_seconds_per_policy": TIMEOUT_SECONDS,
            "job_submit_density": 1.0,
            "enable_alpa": True,
            "dummy_test": False,
            "runout": False,
            "sched_with_opt": "crius only, matching upstream README",
            "verbose": True,
            "environment_overrides": CPU_ENV,
        },
    }
    write_json(out / "smoke-config.json", config)
    return config


def simulate_policy(run_dir, policy):
    from simulator import Simulator

    load_verified_profile()
    os.chdir(run_dir)
    simulator = Simulator(
        policy=policy, trace_type="philly", enable_alpa=True,
        dummy_test=False, sched_with_opt=(policy == "crius"),
        job_submit_density=1.0, verbose=True,
    )
    simulator.trace_manager.trace_dir = str(run_dir / "trace")
    simulator.simulate(
        result_dir=str(run_dir / policy / "results"), max_sched_round=MAX_ROUNDS,
    )


def record_results(policy_dir, policy, status, elapsed, expected):
    import numpy as np

    stdout = (policy_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
    stderr = (policy_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
    allocation = re.compile(
        r"Event-stream scheduling round|Modifying info|allocated nodes|"
        r"Node update info|Clearing occupied resources|released resources|"
        r"Idle resource status|Job alias:|completed and ended|Directly start job|nodes list is|"
        r"has been running with|has been admitted|cannot be allocated|cannot be restarted| - Job job_\d+",
        re.IGNORECASE,
    )
    (policy_dir / "resource-allocation.log").write_text(
        "\n".join(line for line in stdout.splitlines() if allocation.search(line)) + "\n",
        encoding="utf-8",
    )
    results_dir = policy_dir / "results"
    jct_path = results_dir / "jct" / f"{policy}_jct.npy"
    thr_path = results_dir / "thr" / f"{policy}_thr.npy"
    jct = np.load(jct_path, allow_pickle=False) if jct_path.exists() else np.array([])
    throughput = np.load(thr_path, allow_pickle=False) if thr_path.exists() else np.array([])
    solver_statuses = re.findall(r"^\[TMP\] Optimization status: (\w+)", stdout, re.MULTILINE)
    traceback_found = "Traceback (most recent call last)" in stdout or "Traceback (most recent call last)" in stderr
    success = status == 0 and not traceback_found and len(jct) == expected and len(throughput) == MAX_ROUNDS
    if policy in {"sia", "gavel"}:
        success = success and "optimal" in solver_statuses
    result = {
        "policy": policy,
        "status": "passed" if success else "failed",
        "process_exit_code": status,
        "wall_seconds": round(elapsed, 3),
        "job_completion_count": len(jct),
        "expected_jobs": expected,
        "jct_seconds": jct.tolist(),
        "mean_jct_seconds": float(jct.mean()) if len(jct) else None,
        "rounds_recorded": len(throughput),
        "mean_round_throughput_samples_per_second": float(throughput.mean()) if len(throughput) else None,
        "peak_round_throughput_samples_per_second": float(throughput.max()) if len(throughput) else None,
        "solver_statuses": solver_statuses,
        "traceback_found": traceback_found,
    }
    write_json(policy_dir / "metrics.json", result)
    return result


def run_smoke(out):
    out.mkdir(parents=True, exist_ok=False)
    config = prepare_inputs(out)
    results = []
    for policy in POLICIES:
        policy_dir = out / policy
        policy_dir.mkdir()
        command = [
            sys.executable, "-I", "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()),
            "--child-policy", policy, "--output", str(out),
        ]
        write_json(policy_dir / "config.json", {
            **config, "policy": policy, "sched_with_opt": policy == "crius",
            "command": command, "working_directory": str(out),
        })
        (policy_dir / "command.txt").write_text(subprocess.list2cmdline(command) + "\n", encoding="utf-8")
        started = perf_counter()
        with (policy_dir / "stdout.log").open("wb") as stdout, (policy_dir / "stderr.log").open("wb") as stderr:
            try:
                status = subprocess.run(
                    command, cwd=out, stdout=stdout, stderr=stderr, timeout=TIMEOUT_SECONDS, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                stderr.write(f"\nTimed out after {TIMEOUT_SECONDS}s.\n".encode())
                status = 124
        result = record_results(policy_dir, policy, status, perf_counter() - started, len(config["rows"]))
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    write_json(out / "summary.json", results)
    return 0 if all(record["status"] == "passed" for record in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child-policy", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    configure_process()
    if args.child_policy:
        simulate_policy(output, args.child_policy)
    else:
        sys.exit(run_smoke(output))
