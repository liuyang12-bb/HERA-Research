"""Verify the executed frozen matrix and generate reports from native versus common archives."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isclose
from pathlib import Path

from hera.search.budget import SearchBudgetManager
from hera.search.queue_aware import QueueAwareLimits, QueueAwarePlanSelector
from hera_sim.config import SimulationConfig, read, write

from .freeze import INPUTS
from .run import load_case, verify_inputs


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def queue_coverage(root):
    """Audit only the frozen empty topology and read already archived start decisions."""
    cases = {}
    for case in ("A1", "C1"):
        _, work, snapshot = load_case(case)
        limits = QueueAwareLimits()
        settings = SimulationConfig(budget_mode="deterministic_replay").settings()
        selector = QueueAwarePlanSelector(snapshot, work.catalog(), limits)
        representatives = {entry.kind: entry.job for entry in work.trace}
        catalog = {}
        for kind, job in sorted(representatives.items()):
            sku = kind.split("-", 1)[1]
            budget = SearchBudgetManager(settings).start_job()
            rows = {}
            for options in selector._options(job, budget, {}, Counter()):
                nodes = Counter(option.physical.assignments[0][1] for option in options)
                rows[options[0].template.plan.strategy] = dict(sorted(nodes.items()))
            catalog[kind] = {"retained_placements_by_node_and_plan": rows,
                             "matching_nodes": [n.node_id for n in snapshot.nodes if any(g.sku == sku for g in n.gpus)]}
        launches = {}
        for policy in ("HERA", "HERA-queue"):
            raw = read(root / "controlled" / case / f"{policy}.json")
            launches[policy] = dict(sorted(Counter(
                j["allocation"]["nodes"][0] for j in raw["jobs"] if j["start_s"] == 0).items()))
        cases[case] = {"placement_limit_per_plan": limits.placements_per_plan,
                       "templates_on_empty_topology": catalog, "starts_at_zero_by_node": launches}
    write(root / "queue_coverage_witness.json", cases)


def archive(root):
    manifest = read(INPUTS / "manifest.json")
    verify_inputs(manifest)
    provenance = read(root / "run_provenance.json")
    if provenance["input_manifest_sha256"] != digest(INPUTS / "manifest.json"):
        raise ValueError("Result inputs do not match the recorded pre-run manifest")
    files = {tuple(item) for item in manifest["controlled"]}
    attempts = read(root / "controlled_attempts.json")
    actual = {(r["case"], r["policy"]) for r in attempts}
    if files != actual or len(attempts) != len(files) or any(r["status"] != "COMPLETE" for r in attempts):
        raise ValueError("Formal runs differ from the frozen matrix")
    stats = {}
    for case, policy in manifest["controlled"]:
        result = read(root / "controlled" / case / f"{policy}.json")
        expected = read(INPUTS / f"{case}.workload.json")["jobs"]
        m = result["metrics"]
        if (len(expected) != m["submitted_jobs"] or len(expected) != len(result["jobs"])
                or m["completed_jobs"] + m["incomplete_jobs"] != len(expected)):
            raise ValueError("A result omitted or duplicated part of the fixed cohort")
        rows = stats.setdefault(case, {})
        if rows and result["shared_plan_ids"] != next(iter(rows.values()))["shared_plan_ids"]:
            raise ValueError("Common runs used different menus")
        for job, source in zip(result["jobs"], expected, strict=True):
            assert (job["job_id"], job["arrival_s"], job["workload"], job["submitted_optimizer_steps"]) == (
                source["id"], source["arrival_s"], source["workload"], source["steps"])
            if launch := job["allocation"]:
                assert launch["plan_id"] in result["shared_plan_ids"][job["workload"]]
                assert launch["gpu_sku"] == job["workload"].split("-", 1)[1]
            if job["finish_s"] is not None:
                assert isclose(job["jct_s"], job["wait_s"] + job["execution_s"], rel_tol=1e-10)
                assert isclose(job["execution_s"], launch["step_s"] * source["steps"], rel_tol=1e-10)
        if result["termination"] == "COMPLETE":
            assert not result["claims_at_end"] and m["incomplete_jobs"] == 0
            assert isclose(m["mean_jct_s"], m["mean_wait_s"] + m["mean_execution_s"], rel_tol=1e-10)
        else:
            assert m["mean_jct_s"] is None
        if policy == "HERA-queue":
            assert all(r["joint"].get("waiting", 0) <= 32 and r["joint"].get("combinations", 0) <= 256
                       for r in result["rounds"])
        rows[policy] = {**m, "termination": result["termination"], "shared_plan_ids": result["shared_plan_ids"],
                        "diagnostic_wall_ns": result["diagnostic_wall_ns"],
                        "starts_at_first_arrival": len(result["rounds"][0]["committed"]),
                        "fallback_checks": sum(r.get("fallback", {}).get("checks", 0) for r in result["rounds"]),
                        "fallback_successes": sum(r.get("fallback", {}).get("successes", 0) for r in result["rounds"])}
    native = {system: read(root / "native" / f"{system}.json") for system in manifest["native"]}
    for system, raw in native.items():
        if raw["mode"] != "NATIVE" or raw["repository_commit"] != manifest["upstream"][system]:
            raise ValueError("The native episode does not match its pinned strategy")
    count = len(files) + len(native)
    assert count <= manifest["actual_replay_cap"]
    paired = {}
    for case, rows in stats.items():
        h = rows["HERA"]["mean_jct_s"]
        paired[case] = {policy: (rows[policy]["mean_jct_s"] - h) / rows[policy]["mean_jct_s"]
                        if h is not None and rows[policy]["mean_jct_s"] is not None else None
                        for policy in ("Arena-shared", "Rubick-shared") if policy in rows}
    write(root / "summary.json", {"replay_count": count, "controlled": stats, "paired_local_hera_jct_reduction": paired})
    queue_coverage(root)
    from .figures import render
    render(root, stats)
    archive_paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = "".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in archive_paths)
    (root / "SHA256SUMS.txt").write_text(lines, encoding="utf-8", newline="\n")
    print(f"Verified {count} formal replays and hashed {len(archive_paths)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    archive(parser.parse_args().archive)
