"""Run paired CPU-only replays and build auditable per-job and per-round records."""

from collections import Counter
from dataclasses import asdict
from itertools import combinations
from math import isclose
from statistics import mean
from time import perf_counter_ns

from experiments.hera.h2_2.fixtures import GENERATOR
from experiments.hera.h2_2.run_replay import candidate_record, decision_record
from hera.ledger import NodeResourceLedger
from hera.models import Unit
from hera.models.workload import identity
from hera.placement import JointPlacementOptimizer
from hera.scheduler import GPUOnlyPolicy, HeraJointPolicy, Scheduler, SequentialPolicy, TraceReplay
from hera.scheduler.fragmentation import residual_resources

from .fixtures import DATA_CLASS, DESIGN, MAIN


class RecordingLedger(NodeResourceLedger):
    """Record immutable before/after snapshots at actual start boundaries."""

    def __init__(self, initial):
        super().__init__(initial)
        self._prepares = {}
        self.starts = {}

    def reserve(self, candidate, expected_generation):
        before = self.snapshot()
        lease = super().reserve(candidate, expected_generation)
        self._prepares[lease.lease_id] = before
        return lease

    def commit(self, lease_id):
        lease = super().commit(lease_id)
        if lease_id in self._prepares:
            self.starts[lease.owner_id] = self._prepares.pop(lease_id), self.snapshot()
        return lease

    def rollback(self, lease_id):
        lease = super().rollback(lease_id)
        self._prepares.pop(lease_id, None)
        return lease


def hard_checks(option, snapshot):
    report = JointPlacementOptimizer.evaluate(option.allocation, snapshot)
    return {"status": report.status, "issues": [asdict(item) for item in report.checks if item.status != "PASS"]}


def _objectives(option):
    req = option.allocation.requirements
    return {
        "seconds_per_step": option.iteration_seconds,
        "cpu_millicores": _total(item.reserved.demand(Unit.MILLICORES) for item in req.cpu),
        "host_ram_bytes": _total(item.peak.demand(Unit.RAM_BYTES) for item in req.host_memory),
        "vram_bytes": _total(item.peak.demand(Unit.VRAM_BYTES) for item in req.vram),
        "gpu_count": option.allocation.plan.gpu.count,
        "bandwidth_bytes_per_second": (
            None if req.bandwidth is None else _total(item.rate.demand(Unit.BYTES_PER_SECOND) for item in req.bandwidth)
        ),
    }


def _total(values):
    values = tuple(values)
    return None if None in values else sum(values)


def _pareto(a, b):
    if None in a.values() or None in b.values():
        return "UNKNOWN"
    direction = {(a[k] > b[k]) - (a[k] < b[k]) for k in a}
    if {-1, 1} <= direction:
        return "TRADEOFF"
    if -1 in direction:
        return "FIRST_DOMINATES"
    if 1 in direction:
        return "SECOND_DOMINATES"
    return "EQUAL"


def input_manifest(trace):
    snapshot = trace.snapshot
    pools = {name: trace.provider(job) for name, job in trace.jobs.items()}
    candidates = {}
    relations = {}
    expected = {}
    for owner, pool in pools.items():
        expected[owner] = tuple(option.candidate_id for option in pool.options)
        candidates[owner] = [
            {**candidate_record(option), "objectives": _objectives(option),
             "alone": hard_checks(option, snapshot)} for option in pool.options
        ]
        relations[owner] = [
            {"first": a.candidate_id, "second": b.candidate_id,
             "relation": _pareto(_objectives(a), _objectives(b))}
            for a, b in combinations(pool.options, 2)
            if a.placement_key == b.placement_key
            and a.allocation.plan.source.system == b.allocation.plan.source.system
            and a.allocation.plan.gpu.skus == b.allocation.plan.gpu.skus
            and a.allocation.plan.plan_id != b.allocation.plan.plan_id
        ]
    checks = [(owner, row["candidate_id"], row["alone"]) for owner, rows in candidates.items() for row in rows]
    budget = {"top_k": GENERATOR.top_k, "placements_per_plan": GENERATOR.placements_per_plan,
              "search_budget_per_plan": GENERATOR.search_budget}
    fixture = ("experiments/hera/h2_2/fixtures.py" if trace.scenario in DESIGN["legacy_scenarios"]
               else "experiments/hera/h2_3/design.json")
    manifest = {
        "data_class": DATA_CLASS, "scenario": trace.scenario, "trace_id": trace.trace_id,
        "fixture_definition": fixture, "candidate_budget": budget,
        "trace": [asdict(request) for request in trace.requests],
        "inventory": asdict(snapshot),
        "initial_available": residual_resources(snapshot),
        "candidate_ids": expected, "pools": candidates, "dominance_at_equal_gpu_mapping": relations,
        "empty_cluster_eligibility": dict(Counter(row["alone"]["status"] for rows in candidates.values() for row in rows)),
        "probe_pool": [
            {"label": demand.label, "weight": demand.weight, "alternatives": [
                {"candidate_id": obj.candidate_id, "plan": obj.allocation.plan.strategy,
                 "placement": obj.placement_key, "requirements": _objectives(obj)}
                for obj in demand.alternatives
            ]} for demand in trace.forecast.pool
        ],
        "input_digest": identity("h2.3-shared-input", 1, asdict(snapshot),
                                 [asdict(request) for request in trace.requests], expected, checks, budget),
    }
    return expected, manifest


def _make_policy(name, config, forecast):
    if name == "Sequential":
        return SequentialPolicy()
    if name == "GPUOnly":
        return GPUOnlyPolicy()
    return HeraJointPolicy(config, forecast)


def per_job_rows(requests, submitted, starts, completions, observation_end):
    rows = []
    for request in requests:
        owner = request.owner
        start = starts.get(owner)
        arrival = submitted.get(owner)
        finish = completions.get(owner)
        started = start["at_seconds"] if start else None
        if finish is not None:
            status = "COMPLETE"
        elif start is not None:
            status = "RUNNING"
        else:
            status = "PENDING" if arrival is not None else "NOT_SUBMITTED"
        rows.append({
            "job": owner, "kind": request.kind, "remaining_optimizer_steps": request.steps,
            "planned_arrival_seconds": request.arrival_seconds, "submission_seconds": arrival,
            "start_seconds": started, "completion_seconds": finish, "status": status,
            "wait_seconds": started - arrival if start else None,
            "observed_wait_seconds": (started if start else observation_end) - arrival if arrival is not None else None,
            "jct_seconds": finish - arrival if finish is not None else None,
            "selected_candidate_id": start["candidate_id"] if start else None,
        })
    return rows


def cohort_metrics(rows):
    completed = sum(row["status"] == "COMPLETE" for row in rows)
    complete = bool(rows) and completed == len(rows)
    return {
        "submitted_jobs": sum(row["submission_seconds"] is not None for row in rows),
        "cohort_jobs": len(rows),
        "started_jobs": sum(row["start_seconds"] is not None for row in rows),
        "completed_jobs": completed, "unfinished_jobs": len(rows) - completed,
        "complete_mean_wait_seconds": mean(row["wait_seconds"] for row in rows) if complete else None,
        "complete_mean_jct_seconds": mean(row["jct_seconds"] for row in rows) if complete else None,
        "complete_makespan_seconds": (
            max(row["completion_seconds"] for row in rows) - min(row["submission_seconds"] for row in rows)
            if complete else None
        ),
        "completed_subset_mean_jct_seconds": (
            mean(row["jct_seconds"] for row in rows if row["jct_seconds"] is not None) if completed else None
        ),
    }


def _round_rows(result):
    rounds, starts = [], {}
    for record in result.rounds:
        waiting = [decision.job_id for decision in record.decisions]
        decisions = []
        for decision in record.decisions:
            row = decision_record(decision)
            # Lease ownership is unique per job in H2.2. Use a stable owner reference in the exported trace.
            row.pop("lease_id")
            row["waiting_at_decision"] = list(waiting)
            if decision.selected:
                option = decision.selected
                row["selected_plan"] = option.allocation.plan.strategy
                row["selected_placement"] = option.placement_key
                starts[decision.job_id] = {"at_seconds": record.at, "candidate_id": option.candidate_id}
                waiting.remove(decision.job_id)
            decisions.append(row)
        rounds.append({"at_seconds": record.at, "elapsed_ns": record.elapsed_ns,
                       "decisions": decisions, "available_after_round": record.residual})
    return rounds, starts


def _placement_changes(ledger, forecast):
    return {
        name: {"before": residual_resources(before), "after": residual_resources(after),
               "probes_before": asdict(forecast.observe(before)), "probes_after": asdict(forecast.observe(after))}
        for name, (before, after) in ledger.starts.items()
    }


def execute(trace, policy_name, config, expected, manifest, *, mode):
    drain = mode == "drain"
    limit = DESIGN["drain_safety_seconds"] if drain else DESIGN["window_seconds"]
    ledger = RecordingLedger(trace.snapshot)
    policy = _make_policy(policy_name, config, trace.forecast)
    runner = TraceReplay(Scheduler(ledger, policy), trace.provider, fragmentation=trace.forecast)
    before = perf_counter_ns()
    result = runner.run(trace.submits(), horizon_seconds=limit, simulate_execution=True, drain=drain)
    replay_ns = perf_counter_ns() - before
    actual = {job_id: tuple(option.candidate_id for option in pool.options)
              for job_id, pool in result.candidate_sets.items()}
    if actual != {job_id: expected[job_id] for job_id in result.submissions}:
        raise ValueError(f"Candidate mismatch for {trace.trace_id}/{policy_name}/{mode}")
    for decision in result.starts.values():
        (assessment,) = [row for row in decision.evaluations
                         if row.option.candidate_id == decision.selected.candidate_id]
        if not assessment.eligible:
            raise ValueError("A deployed candidate must pass the shared admission rules")
    rounds, starts = _round_rows(result)
    rows = per_job_rows(trace.requests, result.submissions, starts, result.completions, result.observation_end_seconds)
    metrics = cohort_metrics(rows)
    metrics.update({
        "demand_blocking_score": result.average_fragmentation,
        "gpu_reserved_fraction": result.utilization["GPU_SLOT"],
        "cpu_reserved_fraction": result.utilization["CPU"],
        "ram_reserved_fraction": result.utilization["HOST_RAM"],
        "scheduler_total_ns": sum(record.elapsed_ns for record in result.rounds),
        "candidate_generation_total_ns": sum(result.generation_ns.values()),
        "runner_wall_ns": replay_ns,
    })
    return {
        "data_class": DATA_CLASS, "scenario": trace.scenario, "trace_id": trace.trace_id, "mode": mode,
        "policy": policy_name, "input_digest": manifest["input_digest"], "limit_seconds": limit,
        "termination": result.termination, "observation_end_seconds": result.observation_end_seconds,
        "policy_config": asdict(config) if config else None,
        "metrics": metrics, "jobs": rows, "rounds": rounds, "events": result.events,
        "start_transitions": _placement_changes(ledger, trace.forecast),
        "pending": result.pending, "running": result.running, "final_available": result.final_residual,
    }


PAIR_METRICS = ("complete_mean_jct_seconds", "complete_mean_wait_seconds", "complete_makespan_seconds")


def comparison(rows):
    runs = {row["policy"]: row for row in rows}
    baseline, joint = (runs[name] for name in MAIN)
    if baseline["input_digest"] != joint["input_digest"] or baseline["mode"] != joint["mode"]:
        raise ValueError("Pair must share a trace, mode and candidate set")
    output = {"data_class": DATA_CLASS, "scenario": joint["scenario"],
              "trace_id": joint["trace_id"], "mode": joint["mode"]}
    for name in PAIR_METRICS:
        first = baseline["metrics"][name]
        second = joint["metrics"][name]
        difference = second - first if first is not None and second is not None else None
        if difference is None:
            direction = "incomplete"
        elif isclose(difference, 0, abs_tol=1e-9):
            direction = "tie"
        else:
            direction = "improved" if difference < 0 else "regressed"
        output.update({f"sequential_{name}": first, f"joint_{name}": second,
                       f"delta_{name}": difference, f"outcome_{name}": direction})
    return output
