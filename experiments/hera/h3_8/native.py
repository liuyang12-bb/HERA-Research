"""Native-only episodes. Run each upstream simulator in a separate process."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from adapters.arena import ArenaAdapter, upstream_directory
from adapters.observations import measured
from benchmark.fixture import DEFAULT_CONFIG, ROOT, load
from hera_sim.config import write
from hera_sim.metrics import peak_process_memory


def arena():
    cfg, shape, trace = load()
    adapter = ArenaAdapter()
    adapter.initialize_cluster(shape, cfg, "native")
    for job in trace:
        adapter.submit_job(job)
    result = asdict(adapter.schedule())
    result.update(mode="NATIVE", source_sha256=sha256(DEFAULT_CONFIG.read_bytes()).hexdigest(),
                  repository_commit="87b09e9109158e351803a940ef089b75d581485a",
                  scope="Upstream Arena Simulator with its Crius scheduler and benchmark/small.json native projection")
    return result


def rubick():
    root = ROOT / "upstream/rubick/simulator"
    with upstream_directory(root):
        import pandas as pd
        from simulator import Cluster, MorphlingPolicy

        class TimedMorphling(MorphlingPolicy):
            def __init__(self):
                super().__init__()
                self.calls = []
                self.clock = 0

            def optimize(self, *args, **kwargs):
                result, timing = measured(super().optimize, *args, **kwargs)
                self.calls.append({"at_s": self.clock, **timing, "gpu_allocations": dict(result[0]["gpu"])})
                return result

        fixture = ROOT / "experiments/hera/h3_8/inputs/rubick_native.csv"
        policy = TimedMorphling()
        cluster = Cluster(pd.read_csv(fixture), policy, 8, 2, 96, 1600, 0, 0, False)
        starts = {}
        for _ in range(80):
            policy.clock = cluster.current_time + 60
            cluster.step(60)
            for job, nodes in cluster.alloc_result["gpu"].items():
                if nodes:
                    starts.setdefault(job, cluster.current_time)
            if cluster.all_complete():
                break
        jobs = [{"job_id": j.name, "arrival_s": int(j.submission_time), "first_allocation_s": starts.get(j.name),
                 "completion_s": j.completion_time, "native_steps": int(j.completion_steps),
                 "restarts": j.num_restarts} for j in cluster.jobs]
        complete = cluster.all_complete()
        return {"mode": "NATIVE", "repository_commit": "80e85248c65c1ae231e2cf8bbfe0918b7af45c98",
                "native_clock_s": cluster.current_time, "native_interval_s": 60, "native_max_rounds": 80,
                "native_source_sha256": sha256(fixture.read_bytes()).hexdigest(),
                "scope": "Official Rubick Cluster.step and MorphlingPolicy using vit artifact models and traces",
                "shape": {"nodes": 8, "slots_per_node": 2, "cpu_native_per_node": 96, "memory_native_per_node": 1600},
                "jobs": jobs, "native_rounds": cluster.logs, "native_optimize_calls": policy.calls,
                "completion_status": "COMPLETE" if complete else "ROUND_LIMIT",
                "metrics": {"completed_jobs": sum(j["completion_s"] is not None for j in jobs),
                            "mean_jct_s": mean(j["completion_s"] - j["arrival_s"] for j in jobs) if complete else None,
                            "peak_simulator_memory_bytes": peak_process_memory(),
                            "scheduler_wall_ns": sum(r["scheduler_wall_ns"] for r in policy.calls)},
                "raw_native_gpu_map_at_end": cluster.alloc_result["gpu"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=("arena", "rubick"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Preserve native output by choosing a new path")
    started = perf_counter_ns()
    result = arena() if args.system == "arena" else rubick()
    result["native_episode_wall_ns"] = perf_counter_ns() - started
    write(args.output, result)
    print(args.system, "native results at", args.output)


if __name__ == "__main__":
    main()
