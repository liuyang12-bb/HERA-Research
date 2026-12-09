"""Run and archive the sixteen fixed CPU-only Host bottleneck cases."""
import argparse
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import ROOT
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import import_profiles, inventory_and_trace
from experiments.hera.h3_1.run import views
from experiments.hera.h3_2.run import summarize
from experiments.hera.h3_3.run import read, write
from experiments.hera.h3_4.analysis import archive_cohort, host_witnesses, theoretical_reference


FROZEN = Path(__file__).with_name("frozen.json")


def cases(frozen):
    names = tuple(f"{mode}--{condition}--{strategy}"
                  for mode, conditions in frozen["matrix"].items() for condition, strategies in conditions.items()
                  for strategy in strategies)
    if len(names) != frozen["additional_replay_limit"] or len(set(names)) != len(names):
        raise ValueError("The frozen matrix must contain exactly 16 unique small replays")
    return names


def inventory(profile, frozen, works, condition):
    config = {**profile, "capacities": frozen["conditions"],
              "trace": [(frozen["arrival_s"], frozen["workload"], frozen["optimizer_steps"])] * frozen["jobs"]}
    return inventory_and_trace(config, works, condition)


def run_case(name, frozen, profile):
    mode, condition, strategy = name.split("--")
    menu = frozen["strategy_cases"][strategy]["menu"]
    fallback = FallbackConfig(**profile["fallback"])
    if mode == "deterministic_replay":
        fallback = replace(fallback, time_budget_ms=None)
    spec = {**profile["execution"], "budget_mode": mode, "data_class": frozen["data_class"],
            "rubick_cpu_m_per_accounting_unit": profile["rubick_cpu_m_per_accounting_unit"],
            "rubick_host_gib_per_accounting_unit": profile["rubick_host_gib_per_accounting_unit"]}
    bound = {}

    def prepare():
        provider, works = import_profiles(profile)
        view = views(provider)[menu]
        snapshot, trace = inventory(profile, frozen, works, condition)
        catalog = view.catalog()
        if strategy.startswith("hera-"):
            engine = HeraEpisode(snapshot, catalog, works, spec, policy=frozen["hera_policy"],
                                 settings_overrides=frozen["strategy_cases"][strategy]["host_score_overrides"],
                                 retain_candidate_outcomes=False)
        elif strategy == "rubick-common":
            templates = {key: view.execution(key).template for key in view.allowed_execution_plan_ids}
            engine = RubickEpisode(snapshot, templates, spec, fallback_config=fallback, profile_view=view)
        else:
            engine = ArenaAdmissionEpisode(snapshot, view, fallback_config=fallback)
        engine.metadata.update(view.describe())
        bound.update(view=view, trace=trace)
        return snapshot, catalog, trace, engine

    executor_policy = {"rubick-common": "rubick-fallback", "arena-common": "arena"}.get(strategy, "hera")
    case = run_prepared(spec, condition, executor_policy, prepare, diagnostics=spec["diagnostics"],
                        round_log=frozen["round_log"]["mode"], round_sample_limit=frozen["round_log"]["sample_limit"])
    case.update(name=name, menu_mode=menu, mode=strategy, budget_mode=mode, training_budget_per_node=frozen["conditions"][condition])
    for job, entry in zip(case["jobs"], bound["trace"], strict=True):
        assert (job["job_id"], job["arrival_s"], job["optimizer_steps"], job["workload"]) == (
            entry.job.job_id, entry.arrival, entry.job.remaining_optimizer_steps, entry.kind)
        job.update(global_batch=profile["workloads"][entry.kind]["batch"], work_unit="modeled optimizer step")
        if allocation := job["allocation"]:
            row = bound["view"].execution(allocation["plan_id"]).template
            assert row.plan.workload == entry.job.workload and row.seconds == allocation["step_s"]
            if job["completion_s"] is not None:
                assert job["completion_s"] == job["start_s"] + job["optimizer_steps"] * row.seconds
    if case["termination"] == "COMPLETE":
        assert not case["claims_at_end"] and not case["active_leases_at_end"]
    for round_ in case["rounds"]:
        if fallback_audit := round_.get("fallback"):
            assert fallback_audit["checks"] <= fallback.max_checks_per_round
            if mode == "deterministic_replay":
                assert fallback_audit["round_exhaustion"] != "ROUND_TIME"
        if strategy.startswith("hera-"):
            assert all(decision["fragmentation_calls"] == 0 for decision in round_.get("decisions", ()))
    archive_cohort(case)
    return case


def prepare_metadata(out, frozen, profile):
    provider, works = import_profiles(profile)
    by_menu = views(provider)
    full = by_menu["full"]
    bert = [record for key in sorted(full.allowed_execution_plan_ids)
            if (record := full.execution(key)).model_key == frozen["workload"]]
    (ordinary,) = (record for record in bert if record.arena_key and record.template.plan.gpu.count == 1)
    theory = theoretical_reference(ordinary.template.seconds, frozen["optimizer_steps"])
    rows = {}
    for condition in frozen["conditions"]:
        snapshot, trace = inventory(profile, frozen, works, condition)
        rows[condition] = host_witnesses(snapshot, full.catalog(), trace)
    write(out / "theory_and_gate_witnesses.json", {"reference": theory, "by_condition": rows})
    paths = (FROZEN, ROOT / frozen["profile_manifest"], ROOT / frozen["search_config"])
    write(out / "effective_config.json",
          {"frozen": frozen, "input_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths},
           "profile": profile, "bert_profiles": [record.archive() for record in bert],
           "shared_profile_views": {name: view.describe() for name, view in by_menu.items()}})


def aggregate(out, frozen):
    from experiments.hera.h3_4.plots import render

    results = {}
    theory = read(out / "theory_and_gate_witnesses.json")["reference"]
    for name in cases(frozen):
        case = read(out / f"{name}.json")
        summary = summarize(case, read(out / f"{name}.timing.json"))
        summary.update({k: v for k, v in case["cohort"].items() if k != "occupancy_events"})
        summary["fallback_traversal"] = {key: sum(r.get("fallback", {}).get(key, 0) for r in case["rounds"])
                                         for key in ("visited_jobs", "visited_candidates", "seen_skips")}
        if case["condition"] != "roomy" and case["termination"] == "COMPLETE":
            target = theory["lean_packed" if case["mode"] == "hera-full" else "public_best"]
            summary["versus_mechanism_reference_s"] = {
                k: summary["metrics"][k]["value"] - target[f"{k}_s"] for k in ("mean_jct", "makespan")}
        results[name] = summary
    contrasts = {}
    for condition in ("cpu-pressure", "ram-pressure"):
        prefix = f"deterministic_replay--{condition}--"
        full = results[prefix+"hera-full"]
        for baseline in ("hera-common", "hera-full-no-host-cost", "rubick-common", "arena-common"):
            comparison = results[prefix+baseline]
            ratios = {}
            for k in ("mean_jct", "makespan"):
                actual, base = (x["metrics"][k]["value"] for x in (full, comparison))
                ratios[k] = (base - actual) / base if actual is not None and base else None
            contrasts[f"{condition}--{baseline}"] = ratios
    write(out / "summary.json", {"new_replays": len(results), "cases": results, "pressure_reductions_vs_actual": contrasts,
                                 "mechanism_reference": theory})
    render(out)
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = "\n".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in files)
    (out / "SHA256SUMS.txt").write_text(lines + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case")
    parser.add_argument("--finalize", action="store_true", help="Rebuild summaries, figures and digests without replay")
    args = parser.parse_args()
    frozen = read(FROZEN)
    names = cases(frozen)
    profile = read(ROOT / frozen["profile_manifest"])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.case:
        if args.case not in names:
            parser.error("case is outside the frozen matrix")
        result = run_case(args.case, frozen, profile)
        start, cpu = perf_counter_ns(), process_time_ns()
        write(out / f"{args.case}.json", result)
        write(out / f"{args.case}.timing.json", {"result_write_wall_ns": perf_counter_ns()-start,
                                                "result_write_cpu_ns": process_time_ns()-cpu})
        sys.stdout.reconfigure(newline="\n")
        print(args.case, result["termination"], result["metrics"]["completed_jobs"]["value"], "jobs")
        return
    if not args.finalize:
        prepare_metadata(out, frozen, profile)
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
        for name in names:
            print(name, flush=True)
            with (out / f"{name}.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-B", "-m", "experiments.hera.h3_4.run", "--case", name, "--out", str(out)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    aggregate(out, frozen)


if __name__ == "__main__":
    main()
