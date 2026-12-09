"""Execute the sixteen frozen H3.3 comparisons without changing input contracts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import ROOT
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import import_profiles
from experiments.hera.h3_1.run import views
from experiments.hera.h3_2.inputs import inputs
from experiments.hera.h3_2.run import configs as inputs_config, summarize
from hera.scheduler.scalable import COMPLETION_NO_FRAGMENTATION
from hera.search.completion import CompletionLimits


FROZEN = Path(__file__).with_name("frozen.json")
ARCHIVE = ROOT / "research/implementation/hera/h3_2/results"
COUNTERS = ("shadow_static_requests", "shadow_static_cache_hits", "shadow_static_placement_visits",
            "shadow_static_checks", "shadow_dynamic_visits", "shadow_dynamic_failure_hits",
            "shadow_capacity_checks", "fragmentation_calls")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def cases(frozen):
    by_mode = tuple((mode, case, policy) for mode in ("deterministic_replay", "bounded")
                    for case in frozen["suites"][mode] for policy in frozen["policies"])
    rubick = tuple(("deterministic_replay", case, "rubick") for case in frozen["suites"]["rubick"])
    names = tuple("--".join(entry) for entry in (*by_mode, *rubick))
    if len(names) != frozen["max_new_replays"] or len(set(names)) != len(names):
        raise ValueError("Use only the frozen H3.3 matrix")
    return names


def run_case(name, frozen, round_log):
    mode, menu, condition, policy = name.split("--")
    config, h32 = inputs_config()
    dataset = {}
    execution = config["execution"]
    spec = {**execution, "budget_mode": mode, "data_class": "PUBLIC_STEP_TIME_WITH_SYNTHETIC_RESOURCE_CONTRACT",
            "rubick_cpu_m_per_accounting_unit": config["rubick_cpu_m_per_accounting_unit"],
            "rubick_host_gib_per_accounting_unit": config["rubick_host_gib_per_accounting_unit"]}

    def prepare():
        provider, works = import_profiles(config)
        view = views(provider)[menu]
        inventory, trace = inputs(config, h32, works, condition)
        catalog = view.catalog()
        if policy == "rubick":
            templates = {k: view.execution(k).template for k in view.allowed_execution_plan_ids}
            engine = RubickEpisode(inventory, templates, spec,
                                   fallback_config=FallbackConfig(**config["fallback"]), profile_view=view)
        else:
            limit = CompletionLimits(**h32["shadow_limits"]) if policy == COMPLETION_NO_FRAGMENTATION else None
            engine = HeraEpisode(inventory, catalog, works, spec, policy=policy, completion_limits=limit,
                                 changed_prediction_limit=frozen["changed_prediction_limit"],
                                 retain_candidate_outcomes=False)
        engine.metadata.update(view.describe())
        dataset.update(view=view, trace=trace)
        return inventory, catalog, trace, engine

    case = run_prepared(spec, condition, "rubick-fallback" if policy == "rubick" else "hera", prepare,
                        diagnostics=frozen["diagnostics"], round_log=round_log,
                        round_sample_limit=frozen["round_log"]["sample_limit"])
    case.update(mode=policy, menu_mode=menu, budget_mode=mode)
    for job, entry in zip(case["jobs"], dataset["trace"], strict=True):
        assert (job["job_id"], job["arrival_s"], job["optimizer_steps"]) == (
            entry.job.job_id, entry.arrival, entry.job.remaining_optimizer_steps)
        job["global_batch"] = config["workloads"][entry.kind]["batch"]
        job["work_unit"] = "modeled optimizer step"
        if allocation := job["allocation"]:
            profile = dataset["view"].execution(allocation["plan_id"]).template
            assert profile.plan.workload.key == entry.job.workload.key
            assert profile.seconds == allocation["step_s"]
            assert profile.plan.batch.global_samples == job["global_batch"]
            if job["completion_s"] is not None:
                assert job["completion_s"] == job["start_s"] + job["optimizer_steps"] * allocation["step_s"]
    if case["termination"] == "COMPLETE":
        assert not case["active_leases_at_end"] and not case["claims_at_end"]
    for row in case["rounds"]:
        if round_log == "bounded":
            assert "waiting_after" not in row and "running_after" not in row
            for key in ("waiting", "running"):
                assert len(row[f"{key}_sample_after"]) == min(row[f"{key}_count_after"],
                                                             frozen["round_log"]["sample_limit"])
        if policy == "rubick":
            for job_id in row.get("waiting_sample_after", row.get("waiting_after", ())):
                assert row["status_after_admission"][job_id] == "PENDING"
                assert job_id not in row["next_previous"]["gpu"]
            continue
        settings = case["metadata"]["search_settings"]
        assert row.get("round_evaluated", 0) <= settings["max_candidate_evaluations_per_round"]
        for decision in row.get("decisions", ()):
            assert decision["fragmentation_calls"] == 0
            assert decision["feasibility_calls"] + decision.get("shadow_checks", 0) <= settings["max_candidates_per_job"]
            assert decision.get("shadow_checks", 0) <= h32["shadow_limits"]["checks_per_job"]
            assert decision.get("shadow_dynamic_visits", 0) == (
                decision.get("shadow_capacity_checks", 0) + decision.get("shadow_dynamic_failure_hits", 0))
    return case


def effect(case):
    row = summarize(case, {})
    return {key: row[key] for key in ("mean_execution_s", "termination", "single_gpu_jobs", "double_gpu_jobs", "lean_jobs")} | {
        key: row["metrics"][key]["value"] for key in ("mean_jct", "mean_waiting", "makespan", "p95_jct", "completed_jobs")}


def projection_witnesses(case):
    jobs = {row["job_id"]: row for row in case["jobs"]}
    results = []
    for round_ in case["rounds"]:
        at = round_["at"]
        for decision in round_.get("decisions", ()):
            witness = decision.get("completion", {}).get("changed_prediction")
            if witness is None:
                continue
            predictions = []
            for key, plan in witness["waiter_plans"].items():
                actual = jobs[key]
                allocation = actual["allocation"]
                predictions.append({"job": key, "predicted": {**plan, "completion_s": witness["waiter_completion_s"][key]},
                                    "actual": {"plan": allocation["plan"] if allocation else None,
                                               "plan_id": allocation["plan_id"] if allocation else None,
                                               "start_relative_s": actual["start_s"] - at if actual["start_s"] is not None else None,
                                               "finish_relative_s": actual["completion_s"] - at if actual["completion_s"] is not None else None},
                                    "plan_equal": bool(allocation and allocation["plan_id"] == plan["plan_id"])})
            results.append({"at_s": at, "job": decision["job"], "choice": witness, "successors": predictions})
    return results


def aggregate(out, frozen):
    samples, results, reference = {}, {}, {}
    for name in cases(frozen):
        raw = read(out / f"{name}.json")
        info = summarize(raw, read(out / f"{name}.timing.json"))
        decisions = [d for row in raw["rounds"] for d in row.get("decisions", ())]
        status = [d["completion"] for d in decisions if "completion" in d]
        eligible = sum(row["waiters"] > 0 and row["shortlist"] > 1 for row in status)
        complete = sum(row["status"] == "COMPARED" for row in status)
        fallbacks = Counter(row["reason"] for row in status if row["status"] == "NO_FRAGMENTATION_FALLBACK")
        assert complete + sum(fallbacks.values()) == eligible
        info["forecast_outcomes"] = {"eligible": eligible, "completed": complete, "fallbacks": dict(fallbacks),
                                     "complete_ratio": complete / eligible if eligible else None}
        info["cache_and_check_counters"] = {key: sum(d.get(key, 0) for d in decisions) for key in COUNTERS}
        info["rubick_traversal"] = {key: sum(r.get("fallback", {}).get(key, 0) for r in raw["rounds"])
                                    for key in ("visited_jobs", "visited_candidates", "seen_skips")}
        info.update(source="NEW_H3_3_REPLAY", round_log=raw["round_log"], diagnostics=raw["diagnostics"])
        if raw["mode"] == "rubick":
            prior_path = ARCHIVE / f"common--{raw['condition']}--rubick.json"
            prior = read(prior_path)
            info["h3_2_job_records_equal"] = prior["jobs"] == raw["jobs"]
            info["h3_2_retry_events_s"] = prior["retry_events_s"]
        examples = projection_witnesses(raw)
        assert len(examples) <= frozen["changed_prediction_limit"]
        if examples:
            samples[name] = examples
        results[name] = info
    archive_summary = read(ARCHIVE / "summary.json")
    for prefix in frozen["suites"]["deterministic_replay"]:
        for policy in ("legacy", "completion", "arena", "no-fragmentation", "rubick"):
            key = f"{prefix}--{policy}"
            if key not in archive_summary["cases"]:
                continue
            item = archive_summary["cases"][key]
            path = ROOT / item["source"] if item["reused_from_h3_1"] else ARCHIVE / f"{key}.json"
            reference[key] = {"source": "FROZEN_ARCHIVE_EFFECTS_ONLY", "path": path.relative_to(ROOT).as_posix(),
                              "sha256": sha256(path.read_bytes()).hexdigest(), **effect(read(path))}
    write(out / "summary.json", {"new_replays": results, "reused_reference": reference})
    write(out / "prediction_witnesses.json", samples)
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    digest = "\n".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in files)
    (out / "SHA256SUMS.txt").write_text(digest + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--case")
    parser.add_argument("--round-log", choices=("bounded", "full"), default="bounded")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    frozen = read(FROZEN)
    names = cases(frozen)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.case:
        if args.case not in names:
            parser.error("case is outside the frozen matrix")
        case = run_case(args.case, frozen, args.round_log)
        wall, cpu = perf_counter_ns(), process_time_ns()
        write(out / f"{args.case}.json", case)
        write(out / f"{args.case}.timing.json", {"result_write_wall_ns": perf_counter_ns() - wall,
                                                "result_write_cpu_ns": process_time_ns() - cpu})
        print(f"{args.case} {case['termination']} {case['metrics']['completed_jobs']['value']} jobs")
        return
    if not args.finalize:
        (config, h32) = inputs_config()
        bound_paths = (FROZEN, *(ROOT / frozen[key] for key in ("baseline_inputs", "profile_manifest", "search_config")))
        write(out / "effective_config.json", {"base_commit": frozen["base_commit"], "h3_3": frozen,
                                             "h3_2": h32, "profiles": config, "round_log": args.round_log,
                                             "input_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                                                              for p in bound_paths}})
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
        for name in names:
            print(name, flush=True)
            with (out / f"{name}.log").open("w", encoding="utf-8", newline="\n") as log:
                subprocess.run([sys.executable, "-B", "-m", "experiments.hera.h3_3.run", "--case", name,
                                "--out", str(out), "--round-log", args.round_log],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    aggregate(out, frozen)


if __name__ == "__main__":
    main()
