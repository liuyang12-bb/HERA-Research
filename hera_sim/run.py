"""CLI for HERA's independent CPU-only GPU cluster simulator."""
import argparse
from pathlib import Path
from time import perf_counter_ns

from .config import SimulationConfig, read, write
from .inputs import load
from .scheduler_adapter import HeraSchedulerAdapter
from .simulator import Simulator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workload", "cluster", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "simulation.json"
    if path.exists():
        parser.error("Use a fresh output directory to preserve existing results")
    start = perf_counter_ns()
    config = SimulationConfig(**read(args.config)) if args.config else SimulationConfig()
    workload, cluster = load(args.workload, args.cluster)
    adapter = HeraSchedulerAdapter(cluster, workload.catalog(), config)
    prepared = perf_counter_ns()
    result = Simulator(cluster, workload.trace, adapter, config).run()
    result["config"] = config.describe()
    result["initialization_wall_ns"] = prepared - start
    result["simulation_wall_ns"] = perf_counter_ns() - prepared
    write(path, result)
    completed = result["metrics"]["completed_jobs"]
    print(f"{result['termination']} {completed}/{len(workload.trace)} jobs; {path}")


if __name__ == "__main__":
    main()
