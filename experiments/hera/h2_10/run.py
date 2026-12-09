"""Small CPU-only H2.10 comparison on the unchanged H2.9.2 common input."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns

from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import ROOT
from benchmark.replay_diagnostics import SampleLimits
from benchmark.run import omit_host_clock, write
from experiments.hera.h2_9_2.resource_replay import run
from experiments.hera.h2_10.probe_validation import capture

DESIGN = Path(__file__).with_name("design.json")


def effective():
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    source = ROOT / design["input"]
    common = json.loads(source.read_text(encoding="utf-8"))["common"]
    if design["schema_version"] != 1 or len(common["trace"]) != 12 or design["performance_diagnostics"] != "off":
        raise ValueError("H2.10 is limited to its frozen small input")
    return design, source, common


def decisions_only(doc):
    rows = [{k: v for k, v in row.items() if k not in ("candidate_witnesses_before", "candidate_witnesses_after")}
            for row in doc["rounds"]]
    fields = ("policy", "condition", "jobs", "metrics", "termination", "uncompleted_jobs",
              "raw_reservation_integrals", "scheduler_candidate_evaluations", "claims_at_end")
    return omit_host_clock({**{key: doc[key] for key in fields}, "rounds": rows})


def summarize_case(doc):
    decisions = [decision for row in doc["rounds"] for decision in row.get("decisions", ())]
    fallback = [row["fallback"] for row in doc["rounds"] if "fallback" in row]
    return {
        "metrics": doc["metrics"], "termination": doc["termination"], "uncompleted_jobs": doc["uncompleted_jobs"],
        "plans": dict(Counter(row["allocation"]["plan"] for row in doc["jobs"] if row["allocation"])),
        "double_gpu_jobs": sum(row["allocation"]["gpu_count"] == 2 for row in doc["jobs"] if row["allocation"]),
        "claims_at_end": doc["claims_at_end"], "diagnostics": doc["diagnostics"],
        "candidate_evaluations": doc["scheduler_candidate_evaluations"],
        "search_incomplete": sum(decision["status"] == "SEARCH_INCOMPLETE" for decision in decisions),
        "incomplete_search_coverage": sum(decision.get("complete_search") is False for decision in decisions),
        "search_limits": dict(Counter(limit for decision in decisions for limit in decision.get("limits", ()))),
        "round_budget_exhaustions": dict(Counter(row["round_exhaustion"] for row in doc["rounds"]
                                                 if row.get("round_exhaustion"))),
        "native_decision_statuses": dict(Counter(decision["status"] for decision in decisions)),
        "native_rejections": dict(Counter(check["subject"].split("/")[0] for decision in decisions
                                          for check in decision.get("checks", ()))),
        "fallback_checks": sum(row["checks"] for row in fallback),
        "fallback_successes": sum(row["successes"] for row in fallback),
        "fallback_job_limits": sum(len(row["job_limit_hits"]) for row in fallback),
        "fallback_exhaustions": dict(Counter(row["round_exhaustion"] for row in fallback if row["round_exhaustion"])),
        "fallback_attempt_statuses": dict(Counter(attempt["status"] for row in fallback for attempt in row["attempts"])),
        "fallback_rejections": dict(Counter(
            check["subject"].split("/")[0] for row in fallback for attempt in row["attempts"]
            for check in attempt.get("checks", ()))),
        "raw_reservation_integrals": doc["raw_reservation_integrals"], "timing": doc["timing"],
    }


def suite(out, *, verify_diagnostics=False):
    design, source, common = effective()
    config = FallbackConfig(**design["fallback"])
    sampling = SampleLimits(**design["sampled"])
    out.mkdir(parents=True, exist_ok=True)
    checksums = {}
    write_times = {}

    def archive(name, value):
        path = out / f"{name}.json"
        wall, cpu = perf_counter_ns(), process_time_ns()
        write(path, value)
        write_times[name] = {"log_write_wall_ns": perf_counter_ns() - wall, "log_write_cpu_ns": process_time_ns() - cpu,
                             "bytes": path.stat().st_size}
        checksums[name] = sha256(path.read_bytes()).hexdigest()

    archive("effective_config", {"frozen_input_sha256": sha256(source.read_bytes()).hexdigest(),
                                 "h210_config_sha256": sha256(DESIGN.read_bytes()).hexdigest(),
                                 "comparison": design, "frozen_input": common})
    summaries, results = {}, {}

    def execute(name, condition, policy, mode="off", menu="full", budget_mode=None):
        print(name, flush=True)
        spec = {**common, "budget_mode": budget_mode or design["main_budget_mode"]}
        doc = run(spec, condition, policy, diagnostics=mode,
                  sample_limits=sampling if mode == "sampled" else None,
                  fallback_config=config if policy == "rubick-fallback" else None, menu=menu)
        archive(name, doc)
        summaries[name] = summarize_case(doc)
        return doc

    for condition in design["conditions"]:
        for policy in design["policies"]:
            name = f"{policy}-{condition}"
            results[name] = execute(name, condition, policy)
    for condition in design["menu_controls"]:
        execute(f"hera-fast-wide-{condition}", condition, "hera", menu="fast-wide")
    execute("hera-bounded-smoke", "roomy", "hera", budget_mode=design["smoke_budget_mode"])

    probe = capture(common)
    archive("probe_reference", probe)
    if (probe["loss"]["default_probe"] != probe["loss"]["complete_gpu_reference"]
            or probe["roomy"]["default_probe"] != probe["roomy"]["complete_gpu_reference"]):
        raise RuntimeError("The formal pool differed from complete GPU reference in the small witness")

    equivalence = {}
    if verify_diagnostics:
        condition = design["diagnostic_condition"]
        for policy in design["policies"]:
            name = f"{policy}-{condition}"
            full = execute(f"{name}-full", condition, policy, mode="full")
            off = results[name]
            equivalence[policy] = decisions_only(off) == decisions_only(full)
        name = f"hera-{condition}"
        sample = execute(f"{name}-sampled", condition, "hera", mode="sampled")
        equivalence["sampled"] = decisions_only(results[name]) == decisions_only(sample)

    archive("metrics", {"cases": summaries, "diagnostic_decisions_equal": equivalence})
    write(out / "logs_manifest.json", {"case_files_sha256": checksums, "writes": write_times})
    if not all(equivalence.values()):
        raise RuntimeError(f"Diagnostics changed a non-timing outcome: {equivalence}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-diagnostics", action="store_true",
                        help="Run isolated full and sampled correctness controls on one small condition")
    args = parser.parse_args()
    suite(args.out.resolve(), verify_diagnostics=args.verify_diagnostics)


if __name__ == "__main__":
    main()
