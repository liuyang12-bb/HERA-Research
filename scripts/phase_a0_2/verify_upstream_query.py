"""Exercise the pinned Arena query consumer with public records in process memory."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arena = args.arena.resolve()
    out = args.out.resolve()
    if out == arena or arena in out.parents:
        parser.error("Output must be outside the upstream checkout")
    read_only = runpy.run_path(str(Path(__file__).with_name("query_ap_profiles.py")))
    profiles = read_only["Profiles"](arena)
    load_db = profiles.data
    model = "wide_resnet_1B_512"
    device = "2_a40_2_n_2_d"
    sys.path.insert(0, str(arena))
    from db_querier import DatabaseQuerier, QueryConfigs
    from macro.macro_def import PREC

    os.environ["CRIUS_PROF_DB_PATH"] = str(arena / "database/prof_database.pkl")
    os.environ["CRIUS_REVISION_MODE"] = "false"
    os.environ["SCHED_POLICY"] = "crius"
    querier = DatabaseQuerier(runtime_sched=False)

    def probe(search_max=True):
        feasible, throughput, plans = querier.query_db(
            QueryConfigs(2, 2, "a40", "wide_resnet", "1B", 512,
                         search_max=search_max, only_dp=not search_max))
        return {"feasible": bool(feasible), "samples_per_s": float(throughput),
                "plans": None if plans is None else [asdict(p) for p in plans]}

    evidence = {"model": model, "device": device, "published_sections": sorted(querier.prof_db),
                "published_search_max": probe()}
    assert evidence["published_search_max"]["feasible"] and evidence["published_search_max"]["plans"] is None
    querier.prof_db = load_db["estimate"]
    try:
        probe()
    except KeyError as exc:
        evidence["raw_estimate_search_max_error"] = f"{type(exc).__name__}: {exc}"
    else:
        raise AssertionError("Expected the raw estimate file to lack the optimal/all wrapper")

    rows = [row for row in profiles.query("estimate", model, device) if row["status"] == "ESTIMATED"]
    plans = {(row["pp"], row["dp"], row["mp"]):
             tuple(row[k] for k in ("compute_s", "intra_s", "inter_s", "iteration_s"))
             for row in rows}
    assert len(plans) == len(rows) > 1 and (1, 4, 1) in plans and max(v[-1] for v in plans.values()) < 300
    querier.prof_db = {"all": {model: {device: plans}}}
    try:
        probe()
    except AttributeError as exc:
        evidence["tuple_key_search_max_error"] = f"{type(exc).__name__}: {exc}"
    else:
        raise AssertionError("Expected the unmodified consumer's string-key parser to reject tuple keys")
    querier.prof_db = {"all": {model: {device: {str(key): value for key, value in plans.items()}}}}
    evidence["string_key_search_max"] = probe()
    evidence["string_key_only_dp"] = probe(search_max=False)
    assert len(evidence["string_key_search_max"]["plans"]) == len(rows)
    assert evidence["string_key_search_max"]["samples_per_s"] == round(512 / min(v[-1] for v in plans.values()), PREC)
    assert evidence["string_key_only_dp"]["samples_per_s"] == round(512 / plans[(1, 4, 1)][-1], PREC)
    out.mkdir(parents=True, exist_ok=True)
    read_only["dump_json"](out / "UPSTREAM_QUERY_PROBE.json", evidence)
    print(f"Verified published scalar, raw rejection, tuple-key error, {len(plans)} string-key AP rows and DP query")


if __name__ == "__main__":
    main()
