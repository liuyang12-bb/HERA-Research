"""Run the audited smallest fair comparison under the frozen 24-attempt limit."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter_ns

from hera_sim.config import read, write
from hera_sim.inputs import parse_cluster, parse_workload

from .controlled import replay
from .diagnostics import inspect
from .freeze import DESIGN, INPUTS, ROOT, digest
from .reference import materialize, references


def verify_inputs(manifest):
    if (manifest["design_sha256"] != digest(DESIGN)
            or any(digest(INPUTS / p) != v for p, v in manifest["input_sha256"].items())
            or any(digest(ROOT / p) != v for p, v in manifest["native_or_search_input_sha256"].items())):
        raise ValueError("Frozen workloads, profiles or execution inputs changed")


def load_case(case):
    w, c = f"{case}.workload.json", f"{case}.cluster.json"
    data = read(INPUTS / w)
    return data, parse_workload(data, w), parse_cluster(read(INPUTS / c), c)


def preflight(out, manifest):
    path = out / "preflight"
    path.mkdir(parents=True, exist_ok=True)
    screening = {}
    for case, spec in manifest["cases"].items():
        _, workload, snapshot = load_case(case)
        raw, _ = references(snapshot, workload)
        write(path / f"{case}.json", raw)
        ref = raw["reference_schedules"]
        excess = ref["gpu_only"]["metrics"]["host_excess"]
        joint = ref["joint_feasible_reference"]["metrics"]
        if joint["completed"] != spec["jobs"] or any(joint["host_excess"].values()):
            raise ValueError(f"Infeasible controlled scenario: {case}")
        if spec["scene"] == "A" and not (excess["cpu_m"] > 0 and excess["host_ram_bytes"] == 0):
            raise ValueError(f"Scene A lacks its isolated CPU witness: {case}")
        if spec["scene"] == "C" and not all(excess.values()):
            raise ValueError(f"Scene C lacks its CPU/RAM witness: {case}")
        screening[case] = {
            "gpu_only_host_excess": excess, "hard_feasible_reference": joint,
            "best_known_fixed": raw["best_known_fixed"], "lower_bound": raw["lower_bound"],
            "status": {"A": "PRIMARY_CPU", "C": "PRIMARY_JOINT_HOST", "B": "RAM_EVIDENCE_GATE_DESIGN_ONLY",
                       "D": "DEFERRED_UNTIL_A_AND_C_VALIDATED"}[spec["scene"]],
        }
    write(path / "screening.json", screening)


def repo_head():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def select(manifest, group, study):
    if group in ("A", "C"):
        return [(case, p) for case, p in manifest["controlled"] if case[0] == group and p in study["primary_policies"]]
    if group == "secondary":
        return [tuple(x) for x in study["secondary"] if x[0] != "D1"]
    return [("D1", "HERA")]


def save_record(out, case, policy, status, *, message=None):
    path = out / "controlled_attempts.json"
    rows = read(path) if path.is_file() else []
    record = {"case": case, "policy": policy, "status": status}
    if message is not None:
        record["error"] = message
    if status == "STARTED":
        if any((case, policy) == (r["case"], r["policy"]) for r in rows):
            raise ValueError("Replaying a logged input would exceed the no-duplicate protocol")
        rows.append(record)
    else:
        rows[-1] = record
    write(path, rows)


def execute(out, manifest, group, study):
    if not (out / "preflight/screening.json").is_file():
        raise ValueError("Archive the feasibility and theoretical schedule before any formal dispatch")
    candidates = select(manifest, group, study)
    out_cases = out / "controlled"
    out_cases.mkdir(exist_ok=True)
    if group == "D":
        missing = []
        for case, policy in manifest["controlled"]:
            if case[0] in ("A", "C") and policy in study["primary_policies"]:
                raw = out_cases / case / f"{policy}.json"
                if not raw.is_file() or read(raw)["termination"] != "COMPLETE":
                    missing.append((case, policy))
        if missing:
            raise ValueError("Stage D is gated on complete common A/C runs")
    stage = out / "run_provenance.json"
    if not stage.is_file():
        write(stage, {"hera_git_sha": repo_head(), "h3_8_baseline": manifest["baseline"],
                      "input_manifest_sha256": digest(INPUTS / "manifest.json"), "upstream": manifest["upstream"]})
    for case, policy in candidates:
        path = out_cases / case
        path.mkdir(exist_ok=True)
        result_file = path / f"{policy}.json"
        if result_file.is_file():
            print(f"{case} {policy} ARCHIVE_PRESERVED", flush=True)
            continue
        design_case, workload, snapshot = load_case(case)
        save_record(out, case, policy, "STARTED")
        try:
            result = replay(policy, study, workload, design_case, snapshot)
            diagnostic_at = perf_counter_ns()
            options, _ = materialize(snapshot, workload)
            evidence = inspect(result, snapshot, options)
            result["diagnostic_wall_ns"] = perf_counter_ns() - diagnostic_at
            result["metrics"].update(evidence["metrics"])
            result["node_diagnostics"] = evidence
            result["case"] = case
            write(result_file, result)
        except Exception as error:
            save_record(out, case, policy, "FAILED", message=f"{type(error).__name__}: {error}")
            raise
        save_record(out, case, policy, result["termination"])
        print(f"{case} {policy} {result['termination']} {result['metrics']['mean_jct_s']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--group", choices=("preflight", "A", "C", "secondary", "D"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = read(INPUTS / "manifest.json")
    verify_inputs(manifest)
    if args.group == "preflight":
        preflight(args.output, manifest)
    else:
        execute(args.output, manifest, args.group, read(DESIGN))


if __name__ == "__main__":
    main()
