"""Replay the frozen small H3.2 matrix and archive each scheduler episode."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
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
from experiments.hera.h3_1.profiles import MANIFEST, import_profiles
from experiments.hera.h3_1.run import check_case, summary, views
from experiments.hera.h3_2.inputs import FROZEN, feasibility_table, inputs
from experiments.hera.h3_2.witness import cpu_tight_j04
from hera.search.completion import CompletionLimits


H31_RESULTS = ROOT / "research/implementation/hera/h3_1/results"


GROUPS = ("ablation", "comparison", "additional")


def configs():
    return tuple(json.loads(path.read_text(encoding="utf-8-sig")) for path in (ROOT / MANIFEST, FROZEN))


def run_case(name, config, frozen):
    menu, condition, policy = name.split("--")
    execution = config["execution"]
    spec = {**execution, "budget_mode": execution["smoke_budget" if menu == "bounded" else "common_run_budget"],
            "data_class": "PUBLIC_STEP_TIME_WITH_SYNTHETIC_RESOURCE_CONTRACT",
            "rubick_cpu_m_per_accounting_unit": config["rubick_cpu_m_per_accounting_unit"],
            "rubick_host_gib_per_accounting_unit": config["rubick_host_gib_per_accounting_unit"]}
    prepared = {}

    def prepare():
        provider, works = import_profiles(config)
        view = views(provider)["full" if menu == "full" else "common"]
        catalog = view.catalog()
        inventory, trace = inputs(config, frozen, works, condition)
        if policy == "arena":
            engine = ArenaAdmissionEpisode(inventory, view)
        elif policy == "rubick":
            templates = {key: view.execution(key).template for key in view.allowed_execution_plan_ids}
            engine = RubickEpisode(inventory, templates, spec,
                                   fallback_config=FallbackConfig(**config["fallback"]), profile_view=view)
        else:
            sample = frozen["decision_samples"].get(condition) if menu == "common" else None
            engine = HeraEpisode(inventory, catalog, works, spec,
                                 settings_overrides=frozen["ablation_overrides"].get(policy),
                                 decision_sample={**frozen["decision_sample_limits"], "jobs": sample} if sample else None,
                                 completion_limits=CompletionLimits(**frozen["shadow_limits"]) if policy == "completion" else None,
                                 retain_candidate_outcomes=False)
            engine.metadata["forecast_plan_ids"] = sorted(view.allowed_execution_plan_ids)
        engine.metadata.update(view.describe())
        prepared.update(trace=trace, view=view)
        return inventory, catalog, trace, engine

    executor_policy = {"arena": "arena", "rubick": "rubick-fallback"}.get(policy, "hera")
    result = run_prepared(spec, condition, executor_policy, prepare, diagnostics="off")
    result.update(menu_mode="full" if menu == "full" else "common", mode=policy)
    for job, entry in zip(result["jobs"], prepared["trace"], strict=True):
        job["global_batch"] = config["workloads"][entry.kind]["batch"]
        job["work_unit"] = "modeled optimizer step"
        allocation = job["allocation"]
        if allocation:
            view = prepared["view"]
            row = view.execution(allocation["plan_id"]).template
            assert row.plan.workload.key == entry.job.workload.key
            assert allocation["step_s"] == view.prediction(allocation["plan_id"]).template.seconds
            assert job["global_batch"] == row.plan.batch.global_samples
            if job["completion_s"] is not None:
                assert job["completion_s"] == job["start_s"] + job["optimizer_steps"] * allocation["step_s"]
    check_case(name, result)
    return result


def summarize(case, write_timing):
    info = summary(case)
    jobs = case["jobs"]
    info["mean_execution_s"] = None
    info["mean_jct_identity_error_s"] = None
    if case["termination"] == "COMPLETE" and jobs:
        waiting = mean(job["start_s"] - job["arrival_s"] for job in jobs)
        execution = mean(job["completion_s"] - job["start_s"] for job in jobs)
        jct = mean(job["completion_s"] - job["arrival_s"] for job in jobs)
        assert isclose(jct, waiting + execution, rel_tol=1e-12)
        info.update(mean_execution_s=execution, mean_jct_identity_error_s=jct-waiting-execution)
    decisions = [d for round_ in case["rounds"] for d in round_.get("decisions", ())]
    info["comparison_status"] = dict(Counter(d["completion"]["status"] for d in decisions if "completion" in d))
    info["comparison_budget_limits"] = dict(Counter(d["completion"]["reason"] for d in decisions
                                                     if d.get("completion", {}).get("reason")))
    info["single_gpu_jobs"] = sum(job["allocation"]["gpu_count"] == 1 for job in jobs if job["allocation"])
    info["lean_jobs"] = sum("lean-simulated" in job["allocation"]["plan"] for job in jobs if job["allocation"])
    for key in ("feasibility_calls", "placement_branches", "shadow_checks", "prediction_events"):
        info[key] = sum(d.get(key, 0) for d in decisions)
    for key in ("profile_lookup_ns", "node_search_ns", "enumeration_ns", "feasibility_ns", "fragmentation_ns",
                "ranking_ns", "completion_ns"):
        info["timing"][key] = sum(d.get(key, 0) for d in decisions)
    info["timing"].update(write_timing)
    return info


def run_group(out, groups, config, frozen):
    out.mkdir(parents=True, exist_ok=True)
    write(out / "effective_config.json",
          {"h3_1_manifest_sha256": sha256((ROOT / MANIFEST).read_bytes()).hexdigest(),
           "h3_1_search_config_sha256": sha256((ROOT / "experiments/hera/h2_8/search_config.json").read_bytes()).hexdigest(),
           "frozen_h3_2_sha256": sha256(FROZEN.read_bytes()).hexdigest(),
           "h3_1_profiles_and_execution": config, "h3_2": frozen})
    if not (out / "frozen_host_feasibility.json").exists():
        write(out / "frozen_host_feasibility.json", feasibility_table(config, frozen))
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    for name in (case for group in groups for case in frozen["cases"][group]):
        print(name, flush=True)
        with (out / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-B", "-m", "experiments.hera.h3_2.run", "--case", name, "--out", str(out)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)


def aggregate(out, config, frozen, *, require_all=False):
    names = {name for group in GROUPS for name in frozen["cases"][group]}
    if len(names) + len(frozen["cases"]["reuse_arena"]) > 24:
        raise ValueError("The frozen small experiment matrix was expanded")
    entries = {}
    loaded = {}
    reuse = {f"common--{condition}--arena": H31_RESULTS / f"common--{condition}--arena.json"
             for condition in frozen["cases"]["reuse_arena"]}
    for path in sorted(out.glob("*--*--*.json")) + list(reuse.values()):
        if path.name.endswith(".timing.json"):
            continue
        if path.stem not in names | reuse.keys():
            raise ValueError(f"Unplanned case: {path.name}")
        case = json.loads(path.read_text(encoding="utf-8"))
        loaded[path.stem] = case
        assert case["menu_mode"] == ("full" if path.name.startswith("full--") else "common")
        write_time = json.loads(path.with_suffix(".timing.json").read_text(encoding="utf-8"))
        info = summarize(case, write_time)
        info.update(result_sha256=sha256(path.read_bytes()).hexdigest(), reused_from_h3_1=(path.stem in reuse))
        if path.stem in reuse:
            info["source"] = path.relative_to(ROOT).as_posix()
        entries[path.stem] = info
    write(out / "summary.json", {"cases": entries, "executed_cases": len(entries)-len(reuse), "reused_cases": len(reuse)})
    missing = names - loaded.keys()
    if require_all and missing:
        raise ValueError(f"Missing archived cases: {sorted(missing)}")
    if not missing:
        verify(out, config, frozen, loaded)


def verify(out, config, frozen, cases):
    provider, works = import_profiles(config)
    menus = views(provider)
    historical = {}
    for name, case in cases.items():
        menu, condition, policy = name.split("--")
        check_case(name, case)
        view = menus["full" if menu == "full" else "common"]
        assert case["metadata"]["profile_view_hash"] == view.profile_view_hash
        for key in ("allowed_execution_plan_ids", "allowed_prediction_plan_ids"):
            assert case["metadata"][key] == sorted(view.allowed_execution_plan_ids)
        _, trace = inputs(config, frozen, works, condition)
        assert [(row["job_id"], row["arrival_s"], row["workload"], row["optimizer_steps"]) for row in case["jobs"]] == [
            (entry.job.job_id, entry.arrival, entry.kind, entry.job.remaining_optimizer_steps) for entry in trace]
        if policy in ("legacy", "completion", *frozen["ablation_overrides"]):
            settings = case["metadata"]["search_settings"]
            for round_ in case["rounds"]:
                assert round_.get("round_evaluated", 0) <= settings["max_candidate_evaluations_per_round"]
                for row in round_.get("decisions", ()):
                    assert row["feasibility_calls"] + row.get("shadow_checks", 0) <= settings["max_candidates_per_job"]
                    assert row.get("shadow_checks", 0) <= frozen["shadow_limits"]["checks_per_job"]
                    assert len(row.get("score_sample", ())) <= frozen["decision_sample_limits"]["options_per_job"]
            if menu == "bounded":
                assert (settings["per_job_search_budget_ms"], settings["scheduling_round_budget_ms"]) == (5, 100)
        if menu == "common" and condition in ("roomy", "cpu-tight") and policy in ("legacy", "rubick"):
            old_policy = {"legacy": "hera", "rubick": "rubick-fallback"}[policy]
            archive = H31_RESULTS / f"common--{condition}--{old_policy}.json"
            previous = json.loads(archive.read_text(encoding="utf-8"))
            equal = previous["jobs"] == case["jobs"]
            historical[name] = {"archive": archive.relative_to(ROOT).as_posix(), "jobs_equal": equal,
                                "old_retry_events_s": previous["retry_events_s"], "new_retry_events_s": case["retry_events_s"],
                                "old_fallback_checks": sum(r.get("fallback", {}).get("checks", 0) for r in previous["rounds"]),
                                "new_fallback_checks": sum(r.get("fallback", {}).get("checks", 0) for r in case["rounds"])}
            if policy == "legacy":
                assert equal
    witnesses = [cpu_tight_j04(config, frozen, cases[f"common--cpu-tight--{policy}"], policy)
                 for policy in ("legacy", "no-fragmentation")]
    write(out / "cpu_tight_j04_witness.json", witnesses)
    write(out / "verification.json", {"case_count": len(cases), "historical_check": historical,
                                       "frozen_profiles_and_work": "PASS", "ledger_and_budget_caps": "PASS"})
    manifest = "\n".join(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}"
                         for path in sorted(out.iterdir()) if path.is_file() and path.name != "SHA256SUMS.txt")
    (out / "SHA256SUMS.txt").write_text(manifest + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--group", choices=(*GROUPS, "all"), default="all")
    parser.add_argument("--finalize", action="store_true", help="Check and index existing outputs without another replay")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config, frozen = configs()
    out = args.out.resolve()
    if args.finalize:
        aggregate(out, config, frozen, require_all=True)
        return
    if args.case:
        if args.case not in {name for group in GROUPS for name in frozen["cases"][group]}:
            parser.error("case was not in the frozen experiment matrix")
        case = run_case(args.case, config, frozen)
        start, cpu = perf_counter_ns(), process_time_ns()
        write(out / f"{args.case}.json", case)
        write(out / f"{args.case}.timing.json",
              {"result_write_wall_ns": perf_counter_ns()-start, "result_write_cpu_ns": process_time_ns()-cpu})
        return
    groups = GROUPS if args.group == "all" else (args.group,)
    run_group(out, groups, config, frozen)
    aggregate(out, config, frozen, require_all=args.group == "all")


if __name__ == "__main__":
    main()
