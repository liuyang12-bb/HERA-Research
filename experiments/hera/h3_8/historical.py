"""Replay one archived CPU case per historical stage and validate H3.5 from raw observations."""
from pathlib import Path

from experiments.hera.h3_3.run import read
from experiments.hera.h3_4 import run as h34
from experiments.hera.h3_5.profiles import import_directory, source_config
from experiments.hera.h3_6 import profiles as h36_profiles, run as h36
from experiments.hera.h3_7 import profiles as h37_profiles, run as h37

ROOT = Path(__file__).resolve().parents[3]
ARCHIVES = ROOT / "research/implementation/hera"


def verify(stage, name, result):
    old = read(ARCHIVES / stage / "results" / f"{name}.json")

    def signatures(case):
        return [(j["job_id"], j["arrival_s"], j["start_s"], j["completion_s"], j["allocation"]["plan_id"],
                 j["allocation"]["placement_id"], j["allocation"]["gpu_ids"]) for j in case["jobs"]]

    if signatures(old) != signatures(result) or result["claims_at_end"] != old["claims_at_end"]:
        raise RuntimeError(f"{stage} differs from its archived job placements or timings")
    print(f"{stage} {name}: {len(old['jobs'])} job signatures match")


def main():
    f = read(h34.FROZEN)
    name = "deterministic_replay--cpu-pressure--hera-full"
    result = h34.run_case(name, f, read(ROOT / f["profile_manifest"]))
    verify("h3_4", name, result)

    design, source = source_config()
    old = ARCHIVES / "h3_5" / "results"
    if import_directory(old / "raw", design, source) != read(old / "profiles.json"):
        raise RuntimeError("H3.5 measurement import changed")
    print("h3_5: all six raw observations reproduce the archived profile derivation")

    f = read(h36_profiles.FROZEN)
    measured, _, sha = h36_profiles.load_measurements(f)
    key = ("two_slots", "1.00", "HERA")
    verify("h3_6", h36.case_name(key), h36.run_case(key, f, measured, sha))

    f = read(h37_profiles.FROZEN)
    evidence = h37_profiles.audit_profiles(f)
    records, works = h37_profiles.candidate_records(f, evidence)
    name = "B-tight"
    trace = h37.input_rows(f["scenes"][name], f)
    result = h37.run_case(f, name, "HERA-Adaptive", trace, evidence, records, works)
    verify("h3_7", name + "--HERA-Adaptive", result)


if __name__ == "__main__":
    main()
