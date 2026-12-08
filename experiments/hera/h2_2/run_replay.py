"""Reproduce H2.2 from the pinned public CSVs and isolated CPU-only fixtures."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from itertools import permutations
import json
from math import ceil
from pathlib import Path
import random
from statistics import mean, median

from hera.ledger import NodeResourceLedger
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter
from hera.resources import FeasibilityStatus
from hera.scheduler import GPUOnlyPolicy, HeraJointPolicy, JobSubmit, Scheduler, SchedulerConfig, SequentialPolicy, TraceReplay
from hera.scheduler.fragmentation import residual_resources

from .fixtures import GENERATOR, scenario
from .public_replay import CPU_CASES, MODELS, archive_replay, cpu_experiment


ROOT = Path(__file__).resolve().parents[3]
CONFIG = Path(__file__).with_name("policy_weights.json")
HORIZON_SECONDS = 12.0
ARRIVAL_INTERVAL_SECONDS = 1.0
ORDER_SEEDS = {"fragmentation": 2202, "competition": 2203, "arena": 2204, "rubick": 2205, "public_cpu": 2206}
NUM_ORDERS = 10


def arrival_orders(labels, seed):
    return random.Random(seed).sample(list(permutations(sorted(labels))), NUM_ORDERS)


def candidate_record(option):
    allocation = option.allocation
    return {
        "candidate_id": option.candidate_id,
        "plan": asdict(allocation.plan),
        "placement": asdict(allocation.placement),
        "requirements": asdict(allocation.requirements),
        "performance": asdict(option.prediction),
        "sources": [asdict(source) for source in option.sources],
        "conflict": option.ambiguity,
    }


def decision_record(decision):
    evaluations = []
    for evaluation in decision.evaluations:
        failures = [asdict(check) for check in evaluation.feasibility.checks if check.status != FeasibilityStatus.PASS]
        if evaluation.option.iteration_seconds is None:
            failures.append({"status": "UNKNOWN", "code": "PERFORMANCE_UNUSABLE",
                             "subject": evaluation.option.candidate_id,
                             "reason": "Timing is missing, unsupported or conflicting"})
        evaluations.append({
            "candidate_id": evaluation.option.candidate_id,
            "status": evaluation.feasibility.status,
            "gpu_visible": evaluation.gpu_visible,
            "eligible": evaluation.eligible,
            "issues": failures,
        })
    return {
        "job": decision.job_id, "input_generation": decision.generation, "outcome": decision.outcome,
        "ranked": decision.ranking, "attempted": decision.attempted, "evaluations": evaluations,
        "selected": decision.selected.candidate_id if decision.selected else None,
        "lease_id": decision.lease.lease_id if decision.lease else None,
        "claims": [{"domain": str(claim.key), "kind": claim.key.kind, "amount": claim.amount}
                   for claim in decision.lease.claims] if decision.lease else [],
        "score": {**asdict(decision.score), "total": decision.score.total} if decision.score else None,
        "error": decision.error, "duration_ns": decision.duration_ns,
    }


def trace_record(run_id, policy, order, result, audit):
    rounds = [
        {"at_seconds": record.at, "elapsed_ns": record.elapsed_ns, "residual": record.residual,
         "decisions": [decision_record(decision) for decision in record.decisions]}
        for record in result.rounds
    ]
    evaluated = [item for record in rounds for decision in record["decisions"] for item in decision["evaluations"]]
    reasons = Counter(issue["code"] for item in evaluated for issue in item["issues"])
    starts = {
        decision["job"]: {"at_seconds": record["at_seconds"], "candidate_id": decision["selected"]}
        for record in rounds for decision in record["decisions"] if decision["selected"]
    }
    runtimes = [record.elapsed_ns for record in result.rounds]
    completed = len(result.completions)
    metrics = {
        "admission_rate": len(starts) / len(order), "started_jobs": len(starts), "completed_jobs": completed,
        "unfinished_jobs": len(result.pending) + len(result.running),
        "mean_jct_seconds": result.mean_jct_seconds,
        "total_goodput": result.completed_samples / result.horizon_seconds if result.completed_samples is not None else None,
        "gpu_utilization": result.utilization["GPU_SLOT"], "cpu_utilization": result.utilization["CPU"],
        "ram_utilization": result.utilization["HOST_RAM"], "fragmentation": result.average_fragmentation,
        "round_latency_median_ns": median(runtimes), "round_latency_p95_ns": sorted(runtimes)[ceil(len(runtimes) * .95) - 1],
        "unknown_rate": sum(item["status"] == "UNKNOWN" for item in evaluated) / len(evaluated),
        "candidate_evaluations": len(evaluated), "rejection_reasons": dict(sorted(reasons.items())),
    }
    return {
        "run_id": run_id, "policy": policy, "arrival_order": order, "submissions": result.submissions,
        "starts": starts, "completions": result.completions, "pending": result.pending, "running": result.running,
        "events": result.events, "rounds": rounds, "candidate_generation_ns": result.generation_ns,
        "metrics": metrics, "final_residual": result.final_residual,
        "ledger_audit": [asdict(entry) for entry in audit],
    }


def aggregate(traces):
    keys = [name for name in traces[0]["metrics"] if name != "rejection_reasons"]
    metrics = {}
    for key in keys:
        present = [trace["metrics"][key] for trace in traces if trace["metrics"][key] is not None]
        metrics[key] = mean(present) if present else None
    reasons = Counter()
    for trace in traces:
        reasons.update(trace["metrics"]["rejection_reasons"])
    metrics["rejection_reasons"] = dict(sorted(reasons.items()))
    return metrics


def synthetic_experiment(name, config):
    snapshot, jobs, provider, forecast = scenario(name)
    pools = {owner: provider(job) for owner, job in jobs.items()}
    expected = {owner: tuple(option.candidate_id for option in pool.options) for owner, pool in pools.items()}
    traces = []
    for run_id, order in enumerate(arrival_orders(jobs, ORDER_SEEDS[name])):
        events = [JobSubmit(index * ARRIVAL_INTERVAL_SECONDS, jobs[owner]) for index, owner in enumerate(order)]
        for policy in (GPUOnlyPolicy(), SequentialPolicy(), HeraJointPolicy(config, forecast)):
            ledger = NodeResourceLedger(snapshot)
            result = TraceReplay(Scheduler(ledger, policy), provider, fragmentation=forecast).run(
                events, horizon_seconds=HORIZON_SECONDS, simulate_execution=True,
            )
            actual = {owner: tuple(option.candidate_id for option in pool.options)
                      for owner, pool in result.candidate_sets.items()}
            if actual != expected:
                raise ValueError("Fairness check failed: policies received a different candidate set")
            ledger.validate()
            traces.append(trace_record(run_id, policy.name, order, result, ledger.audit_log()))
    policies = ("GPUOnly", "Sequential", "HeraJoint")
    return {
        "data_class": "SYNTHETIC_FIXTURE", "run_seed": ORDER_SEEDS[name], "horizon_seconds": HORIZON_SECONDS,
        "arrival_interval_seconds": ARRIVAL_INTERVAL_SECONDS, "policy_config": asdict(config),
        "candidate_limits": {"top_k": GENERATOR.top_k, "placements_per_plan": GENERATOR.placements_per_plan,
                             "search_budget_per_plan": GENERATOR.search_budget},
        "inventory": asdict(snapshot), "initial_residual": residual_resources(snapshot),
        "forecast_pool": [
            {"label": workload.label, "weight": workload.weight,
             "alternatives": [candidate_record(option) for option in workload.alternatives]}
            for workload in forecast.pool
        ],
        "jobs": {owner: asdict(job) for owner, job in jobs.items()},
        "candidate_pools": {
            owner: {"explored_branches": pool.explored_branches, "search_limited": pool.search_limited,
                    "total_before_top_k": pool.total_before_top_k, "candidates": list(map(candidate_record, pool.options))}
            for owner, pool in pools.items()
        },
        "fairness": {"identical_candidate_ids_verified": True, "shared_ledger_admission": True,
                     "same_inventory_and_events_per_order": True, "policy_reads_actual_future_outcomes": False},
        "runs": traces,
        "aggregate_mean_across_runs": {policy: aggregate([trace for trace in traces if trace["policy"] == policy])
                                       for policy in policies},
    }


def write_json(path, value, *, compact=False):
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, **options) + "\n", encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Directory for reproducible experiment outputs")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    config = SchedulerConfig.read(CONFIG)
    arena, rubick = ArenaProfileAdapter(ROOT), RubickProfileAdapter(ROOT)
    summary = {"schema_version": 1, "orders_per_scenario": NUM_ORDERS, "order_seeds": ORDER_SEEDS,
               "policy_config": asdict(config), "public": {}, "synthetic": {}}
    for system, adapter in (("arena", arena), ("rubick", rubick)):
        result = archive_replay(adapter, system, arrival_orders(MODELS[system], ORDER_SEEDS[system]))
        write_json(args.out / f"{system}_public.json", result)
        summary["public"][system] = result["metrics"]
    cpu = cpu_experiment(rubick, arrival_orders(CPU_CASES, ORDER_SEEDS["public_cpu"]))
    write_json(args.out / "rubick_cpu_projection.json", cpu)
    summary["public"]["rubick_cpu_projection"] = cpu["metrics"]
    rows = []
    for name in ("fragmentation", "competition"):
        data = synthetic_experiment(name, config)
        write_json(args.out / f"{name}_synthetic.json", data, compact=True)
        summary["synthetic"][name] = data["aggregate_mean_across_runs"]
        rows.extend({"scenario": name, "policy": run["policy"], "order_id": run["run_id"],
                     "arrival_order": "/".join(run["arrival_order"]),
                     **{key: value for key, value in run["metrics"].items() if key != "rejection_reasons"}}
                    for run in data["runs"])
    write_json(args.out / "summary.json", summary)
    with (args.out / "synthetic_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Completed 30 public/archive orders and {len(rows)} synthetic policy runs. Results: {args.out}")


if __name__ == "__main__":
    main()
