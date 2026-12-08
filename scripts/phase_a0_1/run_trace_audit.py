"""Observe the original Arena simulator on an unchanged, short Philly burst."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


POLICIES = ("fcfs", "sia", "gavel", "crius")
SOURCE_TRACE = "simulate_trace_philly.csv"
SOURCE_SHA256 = "2a11843d629c9438ba3eedaa81b16d4ec240c0e42870accb7c8fb1ec308dbb55"
ARENA_COMMIT = "87b09e9109158e351803a940ef089b75d581485a"
SOURCE_LINES = (115, 118, 120, 121, 124, 125)  # Includes the CSV header in numbering.
CLUSTER = [{"a40": {"node_num": 2}, "a10": {"node_num": 2}}]
ROUNDS = 600
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg",
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
}


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def initialize(project, out):
    upstream = project / "upstream" / "arena"
    for key in list(os.environ):
        if key.startswith("CRIUS_") or key in {"SCHED_POLICY", "DOWNGRADE_MAX_DEPTH"}:
            del os.environ[key]
    os.environ.update(CPU_ENV)
    os.environ["MPLCONFIGDIR"] = str(out.parent / "matplotlib-cache")
    sys.path[:0] = [str(upstream), str(project / "scripts")]
    from profile_inventory import load_verified_profile

    load_verified_profile()
    return upstream


def prepare(upstream, out):
    from db_querier import DatabaseQuerier, QueryConfigs
    from macro.macro_def import SCHEDULING_INTERVAL
    from profile_inventory import PROFILE, PROFILE_SHA256, load_verified_profile
    from resources.hardware_specs import NODE_CAPACITY

    os.environ["CRIUS_PROF_DB_PATH"] = str(PROFILE)
    os.environ["SCHED_POLICY"] = "gavel"  # Exercise the baseline DP-memory feasibility check.
    profiles = load_verified_profile()[0]["optimal"]
    query = DatabaseQuerier()
    source = upstream / "traces" / SOURCE_TRACE
    if sha(source) != SOURCE_SHA256:
        raise ValueError("The public Philly trace does not match the pinned evidence.")
    with source.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        selected = [(i, row) for i, row in enumerate(reader, 2) if i in SOURCE_LINES]
        fields = reader.fieldnames
    if tuple(i for i, _ in selected) != SOURCE_LINES:
        raise ValueError("Some selected rows were absent.")
    for _, row in selected:
        model, size = row["model_name"].split("__")
        batch, n = int(row["batch_size"]), int(row["num_gpu"])
        gpu = row["gpu_type"]
        cap = NODE_CAPACITY[gpu]
        hosts, per_node = max(1, n // cap), min(n, cap)
        profile = profiles[f"{model}_{size}_{batch}"][f"{hosts}_{gpu}_{hosts}_n_{per_node}_d"]
        if not 0 < profile <= SCHEDULING_INTERVAL or not query.query_db(
            QueryConfigs(hosts, per_node, gpu, model, size, batch, only_dp=True)
        )[0]:
            raise ValueError(f"Selected row fails exact-profile or baseline feasibility: {row}")

    (out / "trace").mkdir()
    (out / "resources").mkdir()
    subset = out / "trace" / SOURCE_TRACE
    with subset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for _, row in selected)
    dump(out / "resources" / "sim_cluster_spec.json", CLUSTER)
    cfg = {
        "arena_commit": ARENA_COMMIT,
        "profile_sha256": PROFILE_SHA256,
        "source_trace_sha256": SOURCE_SHA256,
        "subset_sha256": sha(subset),
        "row_selection": "Six published rows in one short Philly burst, with exact positive optimal and feasible baseline DP lookups at their original request.",
        "rows": [{"source_line": i, **row} for i, row in selected],
        "cluster": CLUSTER,
        "round_seconds": SCHEDULING_INTERVAL, "round_limit": ROUNDS,
        "enable_alpa": True, "sched_with_opt": "crius only", "density": 1.0,
        "cpu_overrides": CPU_ENV,
        "python_version": sys.version,
    }
    dump(out / "case.json", cfg)
    return cfg


class Observer:
    """Record already-applied CRS transitions and actual query flags."""

    def __init__(self, simulator, output):
        from db_querier import DatabaseQuerier
        from resources.resource_interface import ResourceInterface
        from scheduler import Scheduler

        self.output = output
        self.round = -1
        self.schedule = simulator.scheduler.schedule.__func__.__code__
        self.apply = ResourceInterface.apply_sched.__code__
        self.query = DatabaseQuerier.query_db.__code__
        self.phases = {
            method.__code__: method.__name__ for method in (
                Scheduler._fit_new_jobs, Scheduler._optimize_running_jobs,
                Scheduler._running_jobs_upgrade_trial, Scheduler._job_downgrade_search,
                Scheduler._release_resources_and_update_decision_queue, Scheduler._pending_jobs_restart_trial,
            )
        }
        self.phase_calls, self.query_calls, self.transitions = Counter(), Counter(), Counter()
        self.previous = {}
        self.scheduler = simulator.scheduler

    @staticmethod
    def placement(resource):
        occupied = defaultdict(list)
        for node in resource.node_pool.values():
            for gpu in node.gpu_list:
                job = node.gpu_to_job_table[gpu.uuid]["used"]
                if job:
                    occupied[job].append((node.alias, gpu.alias, gpu.type))
        return {job: sorted(gpus) for job, gpus in occupied.items()}

    def on_commit(self, frame):
        current = self.placement(frame.f_locals["self"])
        aliases = {job: alias for alias, job in self.scheduler._jau_table.items()}
        changes = []
        for job in sorted(set(current) | set(self.previous)):
            before, after = self.previous.get(job, []), current.get(job, [])
            if before == after:
                continue
            if not before:
                tags = ["placed"]
            elif not after:
                tags = ["released"]
            else:
                tags = []
                if len(after) != len(before):
                    tags.append("upscale" if len(after) > len(before) else "shrink")
                if {gpu[2] for gpu in before} != {gpu[2] for gpu in after}:
                    tags.append("gpu_type_change")
                if {gpu[0] for gpu in before} != {gpu[0] for gpu in after}:
                    tags.append("node_set_change")
                if not tags:
                    tags.append("gpu_slot_change")
            self.transitions.update(tags)
            changes.append({"job": aliases.get(job, job), "before": before, "after": after, "tags": tags})
        self.previous = current
        if changes:
            caller = frame.f_back.f_code.co_name
            self.output.write(json.dumps({"round": self.round, "caller": caller, "changes": changes}) + "\n")

    def __call__(self, frame, event, arg):
        code = frame.f_code
        if event == "call":
            if code is self.schedule:
                self.round += 1
            elif code is self.query:
                query = frame.f_locals["query_cfgs"]
                flags = (
                    "only_opt" if query.only_opt else "only_dp" if query.only_dp else
                    "search_max" if query.search_max else "default"
                )
                caller = frame.f_back.f_code.co_name
                force = frame.f_locals["force_opt"]
                self.query_calls[f"{caller}:{flags}:force_opt={force}"] += 1
            elif code in self.phases:
                self.phase_calls[self.phases[code]] += 1
        elif event == "return" and code is self.apply:
            self.on_commit(frame)


def child(out, policy):
    from simulator import Simulator

    os.chdir(out)
    simulator = Simulator(policy=policy, trace_type="philly", enable_alpa=True,
                          sched_with_opt=(policy == "crius"), verbose=True)
    simulator.trace_manager.trace_dir = str(out / "trace")
    folder = out / policy
    with (folder / "crs-changes.jsonl").open("w", encoding="utf-8") as stream:
        observer = Observer(simulator, stream)
        sys.setprofile(observer)
        try:
            simulator.simulate(result_dir=str(folder / "results"), max_sched_round=ROUNDS)
        finally:
            sys.setprofile(None)
            dump(folder / "observations.json", {
                "rounds_entered": observer.round + 1,
                "phase_calls": dict(observer.phase_calls),
                "query_calls": dict(observer.query_calls),
                "transitions": dict(observer.transitions),
            })


def run(project, out, cfg):
    import numpy as np

    summary = []
    for policy in POLICIES:
        folder = out / policy
        folder.mkdir()
        command = [sys.executable, "-I", "-B", "-X", "utf8", "-u", str(Path(__file__).resolve()),
                   "--project-root", str(project), "--output", str(out), "--policy", policy]
        dump(folder / "config.json", {**cfg, "policy": policy, "command": command})
        with (folder / "stdout.log").open("wb") as stdout, (folder / "stderr.log").open("wb") as stderr:
            try:
                proc = subprocess.run(command, cwd=out, stdout=stdout, stderr=stderr, timeout=180, check=False)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                stderr.write(b"\nObserver run exceeded its 180-second wall time limit.\n")
                code = 124
        arrays = folder / "results"
        jct = arrays / "jct" / f"{policy}_jct.npy"
        thr = arrays / "thr" / f"{policy}_thr.npy"
        obs = folder / "observations.json"
        observations = json.loads(obs.read_text(encoding="utf-8")) if obs.exists() else {}
        jct_values = np.load(jct, allow_pickle=False).tolist() if jct.exists() else []
        values = np.load(thr, allow_pickle=False) if thr.exists() else np.array([])
        summary.append({
            "policy": policy, "exit_code": code, "completed": len(jct_values), "jct_seconds": jct_values,
            "rounds": len(values), "mean_round_samples_per_second": float(values.mean()) if len(values) else None,
            "peak_round_samples_per_second": float(values.max()) if len(values) else None,
            **observations,
        })
        print(json.dumps(summary[-1]), flush=True)
    dump(out / "summary.json", summary)
    return 0 if all(rec["exit_code"] == 0 and rec["rounds"] == ROUNDS for rec in summary) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--policy", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    project, output = args.project_root.resolve(), args.output.resolve()
    upstream = initialize(project, output)
    if args.policy:
        child(output, args.policy)
    else:
        output.mkdir(parents=True, exist_ok=False)
        sys.exit(run(project, output, prepare(upstream, output)))
