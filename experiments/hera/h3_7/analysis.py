"""Audit resource state transitions and produce a bounded set of decision witnesses."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isclose
from statistics import mean

from adapters.budget import search_settings
from experiments.hera.h2_9_2.resource_replay import instance_on
from experiments.hera.h3_4.analysis import archive_cohort
from hera.index import NodeResourceIndex
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger
from hera.models import Unit
from hera.resources import ResourceKey, ResourceKind, check_candidate_feasibility
from hera.search import AnytimeSearch

POOL = ResourceKind.PARENT_CPU_BUDGET
POOL_FIELD = Unit.PARENT_CPU_BUDGET_BASIS_POINTS.value


def feasibility(snapshot, records, entries):
    """Validate both solo plans and slot/host packing before replay."""
    node = snapshot.nodes[0]
    combo = []
    for labels in (("normal",), ("cpu-lean",), ("normal", "normal"),
                   ("normal", "cpu-lean"), ("cpu-lean", "normal"), ("cpu-lean", "cpu-lean")):
        gate = IndexedResourceLedger(snapshot)
        path = []
        for plan, entry in zip(labels, entries):
            with gate.read() as state:
                item = instance_on(state, records[entry.kind][plan].template, entry.job, node)
                if item is None:
                    path.append({"status": "FAIL", "cause": "NO_GPU_SLOT"})
                    break
                try:
                    gate.reserve_and_commit(item.allocation, item.generation)
                except AdmissionRejected as error:
                    path.append({"status": error.report.status, "checks": [asdict(c) for c in error.report.checks
                                                                           if c.status != "PASS"]})
                    break
                path.append({"status": "PASS"})
        combo.append({"plans": labels, "accepted": len(path) == len(labels) and all(p["status"] == "PASS" for p in path),
                      "path": path})
    singles = {}
    for label, plans in records.items():
        entry = next((e for e in entries if e.kind == label), None)
        if entry is None:
            continue
        gate = IndexedResourceLedger(snapshot)
        with gate.read() as state:
            singles[label] = {name: check_candidate_feasibility(
                instance_on(state, rec.template, entry.job, node).allocation, snapshot).status for name, rec in plans.items()}
    if any(row != {"normal": "PASS", "cpu-lean": "PASS"} for row in singles.values()):
        raise ValueError("Both measured CPU plans must be individually feasible prior to replay")
    expected = [True, True, False, False, False, len(node.gpus) == 2]
    if [row["accepted"] for row in combo] != expected:
        raise ValueError("Frozen inventory did not realize its intended capacity witnesses")
    return {"all_nodes_homogeneous": True, "witness_node": node.node_id, "solo_by_type": singles, "combinations": combo}


def archive_run(result, records, input_rows, profiles, snapshot):
    archive_cohort(result)
    limits = {n.parent_cpu_budget.domain_id: n.parent_cpu_budget.capacity.value for n in snapshot.nodes}
    delta = defaultdict(Counter)
    end_at = result["integral_observation_end_s"]
    delta[0.]
    delta[end_at]
    running_devices = defaultdict(list)
    for entry, job in zip(input_rows, result["jobs"], strict=True):
        assert (job["job_id"], job["arrival_s"], job["optimizer_steps"], job["workload"]) == (
            entry["job_id"], entry["at_s"], entry["optimizer_steps"], entry["workload_type"])
        kind = job["workload"]
        select = records[kind]
        job.update(workload_type=kind, training_model=select["normal"].template.plan.workload.model_revision,
                   alpha_cpu=profiles[kind]["alpha_cpu"], global_batch=entry["global_batch"],
                   training_samples=entry["training_samples"])
        if job["start_s"] is None:
            continue
        allocation = job["allocation"]
        plan = select[allocation["plan"]].template
        assert (allocation["plan_id"], allocation["step_s"], allocation["gpu_count"]) == (
            plan.plan.plan_id, plan.seconds, 1)
        parent = allocation["parent_cpu_budget_domain"]
        assert parent == f"virtual-{allocation['node']}/host-parent"
        share = allocation[POOL_FIELD]
        assert share == plan.parent_cpu_budget.demand(Unit.PARENT_CPU_BUDGET_BASIS_POINTS)
        start, finish = job["start_s"], job["completion_s"]
        delta[start][parent] += share
        running_devices[allocation["gpu_ids"][0]].append((start, finish if finish is not None else end_at))
        if finish is not None:
            delta[finish][parent] -= share
            assert isclose(job["jct_s"], job["waiting_s"] + job["execution_s"], rel_tol=1e-12)
            assert isclose(job["execution_s"], job["optimizer_steps"] * plan.seconds, rel_tol=1e-12)
    for intervals in running_devices.values():
        ordered = sorted(intervals)
        assert all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:]))
    occupied = dict.fromkeys(limits, 0)
    integral, last, events = 0., 0., []
    for at, changes in sorted(delta.items()):
        integral += (at - last) * sum(occupied.values())
        for domain, change in changes.items():
            occupied[domain] += change
            assert 0 <= occupied[domain] <= limits[domain]
        events.append({"at_s": at, "reserved_basis_points": sum(occupied.values()), "domains": occupied.copy()})
        last = at
    assert isclose(integral, result["raw_reservation_integrals"][POOL], rel_tol=1e-12)
    result["cohort"].update(parent_cpu_budget_events=events, parent_budget_capacity_basis_points=sum(limits.values()),
                            parent_cpu_budget_basis_point_seconds=integral)
    if result["termination"] == "COMPLETE":
        assert not any(occupied.values()) and not result["claims_at_end"] and not result["active_leases_at_end"]
    else:
        assert result["metrics"]["mean_jct"]["value"] is None and result["uncompleted_jobs"]
    for round_ in result["rounds"]:
        if "next_previous" not in round_:
            continue
        at = round_["at"]
        actual = {j["job_id"]: j["allocation"] for j in result["jobs"] if j["start_s"] is not None
                  and j["start_s"] <= at and (j["completion_s"] is None or at < j["completion_s"])}
        assert round_["next_previous"]["gpu"] == {owner: [row["native_node"]] for owner, row in actual.items()}
        assert round_["next_previous"]["exec_plan"] == {owner: (row["plan_id"],) for owner, row in actual.items()}


def summary(case):
    rows = case["rounds"]
    metrics = {key: row["value"] for key, row in case["metrics"].items()}
    work = case["jobs"]
    all_finished = case["termination"] == "COMPLETE"
    by_type = {}
    for label in sorted({job["workload"] for job in work}):
        jobs = [job for job in work if job["workload"] == label]
        by_type[label] = {"plan_counts": dict(Counter(j["allocation"]["plan"] for j in jobs if j["allocation"])),
                          "mean_jct": mean(j["jct_s"] for j in jobs) if all_finished else None,
                          "mean_waiting": mean(j["waiting_s"] for j in jobs) if all_finished else None,
                          "mean_execution": mean(j["execution_s"] for j in jobs) if all_finished else None}
    fallback = [r["fallback"] for r in rows if "fallback" in r]
    scheduling = [r for r in rows if "scheduler_wall_ns" in r]
    exhausted = sum(bool(r.get("round_exhaustion") or r.get("fallback", {}).get("round_exhaustion")
                         or r.get("fallback", {}).get("job_limit_hits")
                         or any(set(d.get("limits", ())) & {"JOB_TIME", "ROUND_TIME", "JOB_EVALUATIONS", "ROUND_EVALUATIONS"}
                                for d in r.get("decisions", ()))) for r in scheduling)
    return {
        **metrics, "mean_execution": mean(j["execution_s"] for j in work) if all_finished else None,
        "rounds": len(scheduling), "budget_exhausted_rounds": exhausted,
        "budget_exhaustion_rate": exhausted / len(scheduling) if scheduling else None,
        "candidate_checks": sum(r.get("round_evaluated", 0) for r in rows)
                            if any("round_evaluated" in r for r in rows) else None,
        "fallback_checks": sum(f["checks"] for f in fallback), "fallback_successes": sum(f["successes"] for f in fallback),
        "retry_events": case["retry_events_s"], "uncompleted_jobs": case["uncompleted_jobs"],
        "plan_counts": case["cohort"]["plan_counts"], "by_type": by_type,
        "first_wave_jobs": case["cohort"]["first_wave_jobs"], "gpu_seconds": case["cohort"]["gpu_seconds"],
        "pool_basis_point_seconds": case["cohort"]["parent_cpu_budget_basis_point_seconds"],
        "final_claims": case["claims_at_end"], "timing": case["timing"],
    }


def inspect_choice(state, index, ranking, entry, candidates, row, at):
    """Small offline scoring witness, independent of the timed round."""
    fastest = min(t.seconds for t in candidates)
    options = {}
    for plan in candidates:
        per_node = []
        for node in state.nodes:
            pool = node.parent_cpu_budget
            free = state.free(ResourceKey(POOL, node.node_id, pool.domain_id))
            instance = instance_on(state, plan, entry.job, node)
            if instance is None:
                witness = {"status": "NO_GPU_SLOT"}
            else:
                report = check_candidate_feasibility(instance.allocation, state)
                witness = {"status": report.status, "checks": [asdict(c) for c in report.checks if c.status != "PASS"]}
                if report.status == "PASS":
                    score, progress, cpu, ram, _ = ranking._score_terms(instance, report, fastest, 0.)
                    witness.update(score=score, progress=progress, cpu_cost=cpu, ram_cost=ram)
            per_node.append({"node": node.node_id, "free_basis_points": free,
                             "free_gpu_slots": len(index.free_cards[node.node_id]), **witness})
        options[plan.plan.strategy] = {"plan_id": plan.plan.plan_id, "step_s": plan.seconds, "nodes": per_node}
    return {"job_id": entry.job.job_id, "type": entry.kind, "at_s": at,
            "choice": row["allocation"]["plan"], "node": row["allocation"]["node"],
            "start_s": row["start_s"], "finish_s": row["completion_s"], "score_audit": options}


def witnesses(snapshot, catalog, submissions, case, max_records):
    """Reconstruct only actual commits/releases to explain a small fixed number of choices."""
    gate = IndexedResourceLedger(snapshot)
    records, explained = {}, set()
    jobs = {e.job.job_id: e for e in submissions}
    rows = {j["job_id"]: j for j in case["jobs"]}
    settings = search_settings("deterministic_replay")
    with gate.read() as state:
        index = NodeResourceIndex(state, (p for plans in catalog.full.values() for p in plans))
        ranking = AnytimeSearch(catalog, index, None, settings)
        for round_ in case["rounds"]:
            for owner in round_["completions"]:
                gate.release(owner)
            for decision in round_.get("decisions", ()):
                if decision["status"] != "STARTED":
                    continue
                owner = decision["job"]
                entry, row = jobs[owner], rows[owner]
                candidates = catalog.for_job(entry.job, pareto=False)
                picked = row["allocation"]
                if (entry.kind, picked["plan"]) not in explained and len(records) < max_records:
                    index.sync()
                    record = inspect_choice(state, index, ranking, entry, candidates, row, round_["at"])
                    records[owner] = record
                    explained.add((entry.kind, picked["plan"]))
                plan = next(t for t in candidates if t.plan.plan_id == picked["plan_id"])
                node = state.resource_maps[0][picked["node"]]
                instance = instance_on(state, plan, entry.job, node)
                assert [rank.gpu_id for placed in instance.allocation.placement.nodes for rank in placed.ranks] == picked["gpu_ids"]
                gate.reserve_and_commit(instance.allocation, state.generation)
    assert {str(key): value for key, value in gate.snapshot().usage().items()} == case["claims_at_end"]
    return list(records.values())
