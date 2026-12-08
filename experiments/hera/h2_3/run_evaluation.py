"""Reproduce HERA H2.2 cohorts and H2.3 plan/resource comparisons on CPU."""

import argparse
from collections import Counter, defaultdict
import csv
from contextlib import ExitStack
from dataclasses import asdict
import gzip
from itertools import chain
import json
from math import isclose
from pathlib import Path
from statistics import mean

from experiments.hera.h2_2.run_replay import ORDER_SEEDS

from .evaluation import PAIR_METRICS, comparison, execute, input_manifest
from .fixtures import ABLATIONS, DATA_CLASS, DESIGN, DESIGN_FILE, MAIN, ROOT, demonstrations, grouped_inputs, old_inputs, policies
from .public_profiles import public_manifest


MODES = ("window", "drain")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def json_line(stream, value):
    stream.write((json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _observables(run):
    return [(job["job"], job["start_seconds"], job["completion_seconds"]) for job in run["jobs"]]


def window_equivalence(runs):
    rows = {run["policy"]: run for run in runs}
    results = {}
    for ablation, target in (("NoFragmentation", "Sequential"), ("NoCpuRamCost", "HeraJoint")):
        a, b = rows[ablation], rows[target]
        a_score, b_score = a["metrics"]["demand_blocking_score"], b["metrics"]["demand_blocking_score"]
        results[ablation] = {
            "reference": target,
            "same_started_jobs": a["metrics"]["started_jobs"] == b["metrics"]["started_jobs"],
            "same_job_start_and_completion_times": _observables(a) == _observables(b),
            "same_demand_blocking_score": (
                a_score == b_score or (a_score is not None and b_score is not None and isclose(a_score, b_score, abs_tol=1e-9))
            ),
        }
    return results


def paired_choices(runs, manifest):
    plans = {entry["candidate_id"]: (entry["plan"]["plan_id"], entry["placement"]["placement_id"])
             for pool in manifest["pools"].values() for entry in pool}
    modes = {run["policy"]: run for run in runs}
    first, second = ([row["selected_candidate_id"] for row in modes[policy]["jobs"]] for policy in MAIN)
    decisions = [(plans[a], plans[b]) for a, b in zip(first, second, strict=True) if a and b]
    return {"paired_started_jobs": len(decisions),
            "jobs_with_plan_change": sum(a[0] != b[0] for a, b in decisions),
            "jobs_with_placement_change": sum(a[1] != b[1] for a, b in decisions)}


def _capacity_counts(run, manifest):
    alone = {entry["candidate_id"]: entry["alone"]["status"]
             for pool in manifest["pools"].values() for entry in pool}
    occupied, impossible, unknown = 0, 0, 0
    for rnd in run["rounds"]:
        for decision in rnd["decisions"]:
            for row in decision["evaluations"]:
                if row["status"] == "UNKNOWN":
                    unknown += 1
                if row["status"] == "FAIL":
                    occupied += int(alone[row["candidate_id"]] == "PASS")
                    impossible += int(alone[row["candidate_id"]] == "FAIL")
    return {"transient_candidate_failures": occupied,
            "already_fail_in_empty_cluster_candidate_failures": impossible, "unknown_candidate_evaluations": unknown}


def means_by_group(metric_rows, pairs):
    buckets = defaultdict(list)
    for row in metric_rows:
        buckets[row["scenario"], row["mode"], row["policy"]].append(row)
    groups = {}
    for (scenario, mode, policy), rows in buckets.items():
        numeric = [key for key in rows[0] if key not in ("data_class", "scenario", "trace_id", "mode", "policy", "termination")]
        result = {key: mean(values) if (values := [row[key] for row in rows if row[key] is not None]) else None
                  for key in numeric}
        result["traces"] = len(rows)
        complete_traces = sum(row["unfinished_jobs"] == 0 for row in rows)
        result["complete_cohort_traces"] = complete_traces
        if complete_traces != len(rows):
            for key in PAIR_METRICS:
                result[key] = None
        result["terminations"] = dict(Counter(row["termination"] for row in rows))
        result["wall_metrics_are_not_subtracted_from_simulation"] = True
        groups.setdefault(scenario, {}).setdefault(mode, {})[policy] = result

    directions = {}
    for pair in pairs:
        scenario, mode = pair["scenario"], pair["mode"]
        summary = directions.setdefault(scenario, {}).setdefault(mode, {})
        for key in PAIR_METRICS:
            counts = summary.setdefault(key, dict.fromkeys(("improved", "tie", "regressed", "incomplete"), 0))
            counts[pair[f"outcome_{key}"]] += 1
    return groups, directions


def _evaluate(out, configs):
    metrics, jobs, pairs, ablations = [], [], [], []
    with ExitStack() as stack:
        inputs = stack.enter_context(gzip.open(out / "inputs.jsonl.gz", "wb", compresslevel=6))
        logs = stack.enter_context(gzip.open(out / "replay_logs.jsonl.gz", "wb", compresslevel=6))
        for trace in chain(old_inputs(), demonstrations(), grouped_inputs()):
            manifest_expected, manifest = input_manifest(trace)
            json_line(inputs, manifest)
            legacy = trace.scenario in DESIGN["legacy_scenarios"]
            demo = trace.scenario in DESIGN["demos"]
            policy_names = (*MAIN, *ABLATIONS, "GPUOnly") if legacy else (*MAIN, *ABLATIONS)
            for mode in MODES:
                runs = []
                for policy in policy_names:
                    run = execute(trace, policy, configs[policy], manifest_expected, manifest, mode=mode)
                    counts = _capacity_counts(run, manifest)
                    run["metrics"].update(counts)
                    json_line(logs, run)
                    metadata = {key: run[key] for key in ("data_class", "scenario", "trace_id", "mode", "policy", "termination")}
                    metrics.append({**metadata, **run["metrics"]})
                    jobs.extend({**metadata, **row} for row in run["jobs"])
                    runs.append(run)
                pairs.append({**comparison(runs), **paired_choices(runs, manifest)})
                if legacy and mode == "window":
                    ablations.append({"scenario": trace.scenario, "trace_id": trace.trace_id,
                                      **window_equivalence(runs)})
                if demo and mode == "drain":
                    write_json(out / f"{trace.scenario}.json", {
                        "data_class": DATA_CLASS, "manifest": manifest, "runs": runs,
                    })
    return metrics, jobs, pairs, ablations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plots", action="store_true", help="Generate an SVG chart (requires matplotlib)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    configs = policies()
    metrics, jobs, pairs, ablations = _evaluate(args.out, configs)
    groups, directions = means_by_group(metrics, pairs)
    summary = {
        "data_class": DATA_CLASS, "design": DESIGN_FILE.relative_to(ROOT).as_posix(),
        "configurations": {name: asdict(config) if config else None for name, config in configs.items()},
        "legacy_order_seeds": ORDER_SEEDS, "trace_count": len({row["trace_id"] for row in metrics}),
        "runs_including_window": len(metrics), "legacy_window_ablations": ablations,
        "means": groups, "paired_outcomes": directions,
    }
    write_json(args.out / "summary.json", summary)
    write_csv(args.out / "trace_metrics.csv", metrics)
    write_csv(args.out / "job_metrics.csv", jobs)
    write_csv(args.out / "paired_metrics.csv", pairs)
    public = public_manifest()
    write_json(args.out / "public_profiles.json", public)
    write_csv(args.out / "rubick_thresholds.csv", public["breakpoints"])
    if args.plots:
        from .plot_results import paired_plot
        paired_plot(pairs, args.out / "paired_deltas.svg")
    print(f"{summary['trace_count']} traces, {summary['runs_including_window']} policy/mode runs")
    print(f"Outputs: {args.out}")


if __name__ == "__main__":
    main()
