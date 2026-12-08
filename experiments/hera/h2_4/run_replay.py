"""Paired drain comparison against the immutable H2.3 archive."""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from experiments.hera.h2_3.evaluation import PAIR_METRICS, RecordingLedger, _round_rows, cohort_metrics, input_manifest, per_job_rows
from experiments.hera.h2_3.fixtures import ROOT, grouped_inputs, policies
from experiments.hera.h2_3.run_evaluation import json_line, write_csv, write_json
from hera.scheduler import HeraJointPolicy, SequentialPolicy, TraceReplay
from hera.scheduler.opportunity import OpportunityCostPolicy, QueueScheduler


DESIGN = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf-8"))
POLICIES = ("Sequential", "StaticCost", "PressureGated", "OpportunityAware")
H2_3 = ROOT / DESIGN["archived_inputs"]


class ExplainedRanking:
    def __init__(self, policy):
        self.policy = policy
        self.records = []

    def set_round(self, jobs, candidates):
        if isinstance(self.policy, OpportunityCostPolicy):
            self.policy.set_round(jobs, candidates)

    def rank(self, snapshot, job, evaluations):
        ranking = self.policy.rank(snapshot, job, evaluations)
        reasons = getattr(self.policy, "last_explanations", {})
        scores = {entry.evaluation.option.candidate_id: (
            {**asdict(entry.score), "total": entry.score.total} if entry.score else None
        ) for entry in ranking}
        self.records.append({
            "job": job.job_id, "generation": snapshot.generation,
            "ordering": "Iteration seconds then stable GPU key" if isinstance(self.policy, SequentialPolicy)
            else "Descending joint score then iteration seconds and stable GPU key",
            "scores": scores, "opportunity_details": reasons,
        })
        return ranking


def make_policy(name, config, forecast):
    if name == "Sequential":
        return SequentialPolicy()
    if name == "StaticCost":
        return HeraJointPolicy(config, forecast)
    return OpportunityCostPolicy(config, forecast, mode=name,
                                 min_free_gpus=DESIGN["pressure_gate_min_free_gpus"])


def read_json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def run_policy(trace, name, config, expected):
    policy = ExplainedRanking(make_policy(name, config, trace.forecast))
    ledger = RecordingLedger(trace.snapshot)
    replay = TraceReplay(QueueScheduler(ledger, policy), trace.provider, fragmentation=trace.forecast)
    start = perf_counter_ns()
    result = replay.run(trace.submits(), horizon_seconds=100, simulate_execution=True, drain=True)
    elapsed = perf_counter_ns() - start
    actual = {owner: tuple(option.candidate_id for option in pool.options)
              for owner, pool in result.candidate_sets.items()}
    if actual != expected:
        raise ValueError(f"Candidate pool divergence on {trace.trace_id}/{name}")
    rounds, starts = _round_rows(result)
    decisions = [row for rnd in rounds for row in rnd["decisions"]]
    for row, reason in zip(decisions, policy.records, strict=True):
        if (row["job"], row["input_generation"]) != (reason["job"], reason["generation"]):
            raise ValueError("Ranking trace no longer matches the ledger decision")
        row["ranking_explanation"] = reason
        if row["selected"]:
            if not any(check["candidate_id"] == row["selected"] and check["eligible"] for check in row["evaluations"]):
                raise ValueError("Selected candidate failed hard eligibility")
    rows = per_job_rows(trace.requests, result.submissions, starts, result.completions, result.observation_end_seconds)
    return {
        "data_class": DESIGN["data_class"], "scenario": trace.scenario, "trace_id": trace.trace_id,
        "policy": name, "termination": result.termination, "jobs": rows, "rounds": rounds, "events": result.events,
        "metrics": {**cohort_metrics(rows),
                    "gpu_reserved_fraction": result.utilization["GPU_SLOT"],
                    "cpu_reserved_fraction": result.utilization["CPU"],
                    "ram_reserved_fraction": result.utilization["HOST_RAM"],
                    "demand_blocking_score": result.average_fragmentation,
                    "scheduler_wall_ns": sum(rnd.elapsed_ns for rnd in result.rounds),
                    "candidate_generation_ns": sum(result.generation_ns.values()),
                    "replay_wall_ns": elapsed},
    }


def paired(matrix):
    for reference in ("Sequential", "StaticCost"):
        baseline = matrix[reference]
        for name, challenger in matrix.items():
            if name in (reference, "Sequential"):
                continue
            row = {key: challenger[key] for key in ("data_class", "scenario", "trace_id", "policy")}
            row["reference"] = reference
            for metric in PAIR_METRICS:
                a, b = baseline["metrics"][metric], challenger["metrics"][metric]
                delta = b - a if a is not None and b is not None else None
                direction = ("incomplete" if delta is None else "tie" if isclose(delta, 0.0, abs_tol=1e-9)
                             else "improved" if delta < 0 else "regressed")
                row.update({f"delta_{metric}": delta, f"outcome_{metric}": direction})
            yield row


def _summary(rows, pairs):
    counts = {}
    metrics = {}
    for scenario in DESIGN["scenarios"]:
        metrics[scenario] = {}
        counts[scenario] = {}
        for name in POLICIES:
            selected = [row for row in rows if row["scenario"] == scenario and row["policy"] == name]
            metrics[scenario][name] = {
                key: mean(values) if None not in (values := [row[key] for row in selected]) else None
                for key in selected[0] if key not in ("data_class", "scenario", "trace_id", "policy", "termination")
            }
            metrics[scenario][name]["terminations"] = dict(Counter(row["termination"] for row in selected))
        for reference in ("Sequential", "StaticCost"):
            counts[scenario][reference] = {
                name: {metric: dict(Counter(row[f"outcome_{metric}"] for row in pairs if row["scenario"] == scenario
                                            and row["reference"] == reference and row["policy"] == name))
                       for metric in PAIR_METRICS}
                for name in POLICIES if name not in (reference, "Sequential")
            }
    return {"data_class": DESIGN["data_class"], "means": metrics, "paired_outcomes": counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    archived = {row["trace_id"]: row for row in read_json_lines(H2_3)
                if row["scenario"] in DESIGN["scenarios"]}
    baseline_jobs = {}
    for row in read_json_lines(H2_3.with_name("replay_logs.jsonl.gz")):
        if row["mode"] == "drain" and row["scenario"] in DESIGN["scenarios"]:
            baseline_jobs[row["trace_id"], row["policy"]] = row["jobs"]
    config = policies()["HeraJoint"]
    traces, job_rows, pair_rows = [], [], []
    with gzip.open(args.out / "decisions.jsonl.gz", "wb", compresslevel=6) as log:
        for trace in grouped_inputs():
            expected, manifest = input_manifest(trace)
            recorded = archived.pop(trace.trace_id)
            if json.loads(json.dumps(manifest)) != recorded:
                raise ValueError(f"H2.3 input divergence on {trace.trace_id}")
            matrix = {}
            for name in POLICIES:
                row = run_policy(trace, name, config, expected)
                reference = {"Sequential": "Sequential", "StaticCost": "HeraJoint"}.get(name)
                if reference and row["jobs"] != baseline_jobs[trace.trace_id, reference]:
                    raise ValueError(f"H2.3 baseline reproduction mismatch on {trace.trace_id}/{name}")
                row["input_digest"] = manifest["input_digest"]
                json_line(log, row)
                info = {key: row[key] for key in ("data_class", "scenario", "trace_id", "policy", "termination")}
                traces.append({**info, **row["metrics"]})
                job_rows.extend({**info, **job} for job in row["jobs"])
                matrix[name] = row
            pair_rows.extend(paired(matrix))
    if archived or len(traces) != DESIGN["archive_trace_count"] * len(POLICIES):
        raise ValueError("Replay did not cover the full frozen cohort")
    write_csv(args.out / "trace_metrics.csv", traces)
    write_csv(args.out / "jobs.csv", job_rows)
    write_csv(args.out / "paired.csv", pair_rows)
    write_json(args.out / "summary.json", {
        **_summary(traces, pair_rows), "design": DESIGN, "base_score": asdict(config), "runs": len(traces),
    })
    print(f"{len(traces)} policy runs, {len(traces) // len(POLICIES)} fixed H2.3 traces")


if __name__ == "__main__":
    main()
