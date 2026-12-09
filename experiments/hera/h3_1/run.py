"""CPU-only comparison on the one frozen H3.1 trace."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import ROOT
from benchmark.run import write
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import MANIFEST, import_profiles, inventory_and_trace


CONDITIONS = ("roomy", "cpu-tight", "ram-tight")
POLICIES = ("hera", "rubick-fallback", "arena")
COMMON_CASES = tuple(f"common--{condition}--{policy}" for condition in CONDITIONS for policy in POLICIES)
FULL_CASES = tuple(f"full--{condition}--hera" for condition in CONDITIONS)
SMOKE = "bounded--roomy--hera"
CASES = (*COMMON_CASES, *FULL_CASES, SMOKE)


def views(provider):
    native = {key for key, row in provider.records.items() if row.arena_key is not None}
    full = provider.records.keys()
    return {"common": provider.view(native, native, "h3.1-common-opaque-v1"),
            "full": provider.view(full, full, "h3.1-hera-extended-v1")}


def run_case(name, config, *, budget_override=None):
    kind, condition, policy = name.split("--")
    execution = config["execution"]
    budget = budget_override or execution["smoke_budget" if kind == "bounded" else "common_run_budget"]
    spec = {**execution, "budget_mode": budget, "data_class": "PUBLIC_STEP_TIME_WITH_SYNTHETIC_RESOURCE_CONTRACT",
            "rubick_cpu_m_per_accounting_unit": config["rubick_cpu_m_per_accounting_unit"],
            "rubick_host_gib_per_accounting_unit": config["rubick_host_gib_per_accounting_unit"]}
    prepared = {}

    def prepare():
        provider, works = import_profiles(config)
        view = views(provider)["full" if kind == "full" else "common"]
        catalog = view.catalog()
        inventory, trace = inventory_and_trace(config, works, condition)
        if policy == "hera":
            # One fenced directory drives actual candidates and all forecast probes.
            engine = HeraEpisode(inventory, catalog, works, spec)
        elif policy == "rubick-fallback":
            templates = {key: view.execution(key).template for key in view.allowed_execution_plan_ids}
            engine = RubickEpisode(inventory, templates, spec, fallback_config=FallbackConfig(**config["fallback"]),
                                   profile_view=view)
        elif policy == "arena":
            engine = ArenaAdmissionEpisode(inventory, view)
        else:
            raise ValueError(policy)
        engine.metadata.update(view.describe())
        if policy == "hera":
            engine.metadata["forecast_plan_ids"] = sorted(view.allowed_execution_plan_ids)
        prepared.update(view=view, trace=trace)
        return inventory, catalog, trace, engine

    result = run_prepared(spec, condition, policy, prepare, diagnostics=execution["diagnostics"])
    view = prepared["view"]
    for job, entry in zip(result["jobs"], prepared["trace"], strict=True):
        job["global_batch"] = config["workloads"][entry.kind]["batch"]
        job["work_unit"] = "modeled optimizer step"
        row = job["allocation"]
        if row:
            profile = view.execution(row["plan_id"]).template
            assert profile.plan.workload.key == entry.job.workload.key
            assert row["step_s"] == view.prediction(row["plan_id"]).template.seconds
            assert profile.plan.batch.global_samples == job["global_batch"]
            if job["completion_s"] is not None:
                assert job["completion_s"] == job["start_s"] + row["step_s"] * job["optimizer_steps"]
    result["menu_mode"] = kind
    return result


def summary(case):
    rounds = case["rounds"]
    decisions = [d for row in rounds for d in row.get("decisions", ())]
    arena_calls = [call for d in decisions for call in d.get("native_proposals", ())]
    attempts = [a for d in decisions for a in d.get("admission_attempts", ())]
    fallback = [row["fallback"] for row in rounds if "fallback" in row]
    rejected = [check for row in [*decisions, *attempts,
                                  *(a for f in fallback for a in f["attempts"])] for check in row.get("checks", ())]
    native_wall = sum(row.get("official_call", {}).get("scheduler_wall_ns", 0) for row in rounds)
    native_cpu = sum(row.get("official_call", {}).get("scheduler_cpu_ns", 0) for row in rounds)
    native_wall += sum(row["scheduler_wall_ns"] for row in arena_calls)
    native_cpu += sum(row["scheduler_cpu_ns"] for row in arena_calls)
    accepted = [job["allocation"] for job in case["jobs"] if job["allocation"]]
    rejection_categories = Counter(check["subject"].split("/", 1)[0] for check in rejected)
    for decision in decisions:
        rejection_categories.update(decision.get("evaluated_gate_rejections", {}))
    return {"metrics": case["metrics"], "termination": case["termination"], "uncompleted_jobs": case["uncompleted_jobs"],
            "stop_reason": case["stop_reason"], "profile_view_hash": case["metadata"]["profile_view_hash"],
            "allowed_execution_plan_ids": case["metadata"]["allowed_execution_plan_ids"],
            "allowed_prediction_plan_ids": case["metadata"]["allowed_prediction_plan_ids"],
            "plans": dict(Counter(row["plan"] for row in accepted)),
            "double_gpu_jobs": sum(row["gpu_count"] == 2 for row in accepted),
            "candidate_evaluations": case["scheduler_candidate_evaluations"],
            "hard_gate_rejections": dict(rejection_categories),
            "decisions": dict(Counter(row["status"] for row in decisions)),
            "native_calls": len(arena_calls) + sum("official_call" in row for row in rounds),
            "holdover_retry_events": case["retry_events_s"],
            "search_limits": dict(Counter(limit for d in decisions for limit in d.get("limits", ()))),
            "round_limits": dict(Counter(row["round_exhaustion"] for row in rounds if row.get("round_exhaustion"))),
            "fallback_checks": sum(f["checks"] for f in fallback),
            "fallback_successes": sum(f["successes"] for f in fallback),
            "fallback_caps": dict(Counter(row["round_exhaustion"] for row in fallback if row["round_exhaustion"])),
            "arena_alternative_admissions": sum(len(d.get("admission_attempts", ())) > 1
                                                 and d["status"] == "STARTED" for d in decisions),
            "timing": {**case["timing"], "native_phase_wall_ns": native_wall, "native_phase_cpu_ns": native_cpu}}


def check_case(name, case):
    jobs = case["jobs"]
    if case["termination"] == "COMPLETE":
        assert not case["active_leases_at_end"] and not case["claims_at_end"]
        assert mean(job["completion_s"] - job["arrival_s"] for job in jobs) == case["metrics"]["mean_jct"]["value"]
    for round_ in case["rounds"]:
        if "status_after_admission" in round_:
            for key in round_["waiting_after"]:
                assert round_["status_after_admission"][key] == "PENDING"
                assert key not in round_["next_previous"]["gpu"]
        for decision in round_.get("decisions", ()):
            for proposal in decision.get("native_proposals", ()):
                assert proposal["function"] == "Scheduler._fit_one_job"
                for query in proposal["profile_queries"]:
                    if query["status"] == "HIT":
                        assert query["plan_id"] in case["metadata"]["allowed_prediction_plan_ids"]
    assert case["diagnostics"]["records"] == 0, name


def suite(out, config):
    out.mkdir(parents=True, exist_ok=True)
    provider, _ = import_profiles(config)
    manifest = ROOT / MANIFEST
    write(out / "effective_profiles.json",
          {"profile_manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
           "source_files_sha256": {str(path.relative_to(ROOT).as_posix()): sha256(path.read_bytes()).hexdigest()
                                   for path in (ROOT / config["source"]["database"],
                                                *(ROOT / config["source"]["raw_root"] / f"{k}.pkl"
                                                  for k in config["workloads"]))},
           "config": config, "profiles": [provider.records[k].archive() for k in sorted(provider.records)],
           "views": {key: view.describe() for key, view in views(provider).items()}})
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    cases = {}
    common_hash = views(provider)["common"].profile_view_hash
    for name in CASES:
        print(name, flush=True)
        file = out / f"{name}.json"
        clock = out / f"{name}.timing.json"
        with (out / f"{name}.log").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-m", "experiments.hera.h3_1.run", "--case", name, "--out", str(file),
                            "--write-timing", str(clock)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           check=True, timeout=90)
        case = json.loads(file.read_text(encoding="utf-8"))
        check_case(name, case)
        if case["menu_mode"] == "common":
            assert case["metadata"]["profile_view_hash"] == common_hash
            assert case["metadata"]["allowed_execution_plan_ids"] == case["metadata"]["allowed_prediction_plan_ids"]
        cases[name] = summary(case)
        cases[name]["timing"].update(json.loads(clock.read_text(encoding="utf-8")))
        cases[name]["result_sha256"] = sha256(file.read_bytes()).hexdigest()
    reuse = {f"full--{condition}--{policy}": f"common--{condition}--{policy}"
             for condition in CONDITIONS for policy in ("rubick-fallback", "arena")}
    write(out / "summary.json", {"cases": cases, "reused_full_menu_cases": reuse})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--write-timing", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["execution"]["diagnostics"] != "off":
        raise ValueError("Expected the fixed H3.1 profile and diagnostics-off replay")
    if args.case:
        case = run_case(args.case, config)
        begins, cpu = perf_counter_ns(), process_time_ns()
        write(args.out, case)
        if args.write_timing:
            write(args.write_timing, {"result_write_wall_ns": perf_counter_ns()-begins,
                                      "result_write_cpu_ns": process_time_ns()-cpu})
    else:
        suite(args.out.resolve(), config)


if __name__ == "__main__":
    main()
