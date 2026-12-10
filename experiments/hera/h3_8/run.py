"""Run one frozen controlled scene on the independent simulator."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from hera_sim.config import read, write
from hera_sim.inputs import parse_cluster, parse_workload

from .controlled import replay, theory_and_feasibility
from .freeze import INPUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("tight24", "staggered48"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_file = INPUTS / "manifest.json"
    manifest = read(manifest_file)
    (case,) = (r for r in manifest["suite"] if r["name"] == args.scene)
    cluster_file = INPUTS / f"{args.scene}.cluster.json"
    workload_file = INPUTS / f"{args.scene}.workload.json"
    description = read(workload_file)
    snapshot = parse_cluster(read(cluster_file), cluster_file.name)
    workload = parse_workload(description, workload_file.name)
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / f"{view}.json").exists() for view in case["views"]):
        parser.error("The controlled case output already has raw results")
    write(args.output / "preflight.json", {
        **theory_and_feasibility(snapshot, workload),
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (manifest_file, cluster_file, workload_file)},
    })
    summary = {}
    for view in case["views"]:
        result = replay(view, manifest, workload, description, snapshot)
        path = args.output / f"{view}.json"
        before = perf_counter_ns()
        write(path, result)
        summary[view] = {
            **result["metrics"], "menu": result["menu"], "termination": result["termination"],
            "replay_wall_ns": result["replay_wall_ns"], "initialize_wall_ns": result["initialize_wall_ns"],
            "write_wall_ns": perf_counter_ns() - before,
        }
        print(args.scene, view, result["termination"], result["metrics"]["mean_jct_s"], flush=True)
    write(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
