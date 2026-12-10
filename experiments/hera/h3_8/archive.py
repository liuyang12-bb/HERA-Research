"""Verify the frozen result cohort and write its SHA256 manifest."""
import argparse
from hashlib import sha256
from math import isclose
from pathlib import Path

from hera_sim.config import read, write

from .freeze import INPUTS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(root):
    frozen = read(INPUTS / "manifest.json")
    comparison = {}
    for scene in frozen["suite"]:
        path = root / "controlled" / scene["name"]
        arrivals = read(INPUTS / f"{scene['name']}.workload.json")["jobs"]
        fingerprints = read(path / "preflight.json")["input_sha256"]
        if any(digest(INPUTS / filename) != sha for filename, sha in fingerprints.items()):
            raise ValueError("Frozen input digest differs from preflight")
        summaries = read(path / "summary.json")
        maxima = {"waiting": 0, "combinations": 0}
        wall = {}
        for policy in scene["views"]:
            raw = read(path / f"{policy}.json")
            jobs = raw["jobs"]
            m = raw["metrics"]
            assert len(jobs) == m["completed_jobs"] == scene["number_jobs"]
            assert raw["termination"] == "COMPLETE" and m["admission_rate"] == 1 and not raw["claims_at_end"]
            assert isclose(raw["simulation_end_s"], max(j["finish_s"] for j in jobs), rel_tol=1e-12)
            assert raw["metrics"]["mean_jct_s"] == summaries[policy]["mean_jct_s"]
            for j, source in zip(jobs, arrivals, strict=True):
                assert (j["job_id"], j["arrival_s"], j["workload"], j["submitted_optimizer_steps"]) == (
                    source["id"], source["arrival_s"], source["workload"], source["steps"])
                assert j["remaining_optimizer_steps"] == 0
                assert isclose(j["wait_s"] + j["execution_s"], j["jct_s"], abs_tol=1e-9)
                assert isclose(j["execution_s"], source["steps"] * j["allocation"]["step_s"], rel_tol=1e-9)
            if policy == "HERA-queue":
                rows = [r["joint"] for r in raw["rounds"]]
                for key, upper in (("waiting", 32), ("combinations", 256)):
                    maxima[key] = max(row.get(key, 0) for row in rows)
                    assert maxima[key] <= upper
            wall[policy] = m["scheduler_wall_ns"]
        comparison[scene["name"]] = {"valid_cases": len(summaries), "submitted_per_case": len(arrivals),
                                     "joint_maxima": maxima, "scheduler_wall_ns": wall}
    if (root / "native/hera_bounded/simulation.json").is_file():
        b = read(root / "native/hera_bounded/simulation.json")
        assert b["termination"] == "COMPLETE" and not b["claims_at_end"] and b["metrics"]["completed_jobs"] == 24
        assert b["config"]["effective_search"]["per_job_search_budget_ms"] == 5
        assert b["config"]["effective_search"]["scheduling_round_budget_ms"] == 100
    write(root / "verification.json", comparison)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    checksum = "".join(f"{digest(p)}  {p.relative_to(root).as_posix()}\n" for p in paths)
    (root / "SHA256SUMS.txt").write_text(checksum, encoding="utf-8", newline="\n")
    print(f"Verified {sum(r['valid_cases'] for r in comparison.values())} controlled cases; hashed {len(paths)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    check(parser.parse_args().archive)
