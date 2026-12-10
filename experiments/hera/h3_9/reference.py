"""Facility and schedule witnesses, independent of any measured scheduler outcome."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations

from hera.ledger.indexed import ResourceStateSummary
from hera.resources import ResourceKind
from hera.resources.feasibility import resolve_candidate_constraints
from hera.search.placement import PlacementTemplate

GPU = ResourceKind.GPU_SLOT
CPU = ResourceKind.CPU
RAM = ResourceKind.HOST_RAM
HOST = (CPU, RAM)


@dataclass(frozen=True, slots=True)
class Option:
    plan: object
    node: str
    gpus: tuple
    claims: tuple


def materialize(snapshot, workload):
    """Enumerate the small declared same-node menu and resolve the actual shared-gate claims."""
    state = ResourceStateSummary(snapshot)
    by_kind = {entry.kind: entry.job for entry in workload.trace}
    options, table = {}, []
    for kind, plans in workload.records.items():
        job = by_kind[kind]
        options[kind] = []
        for plan in plans:
            (group,) = plan.plan.gpu.groups
            for node in state.nodes:
                compatible = [g for g in node.gpus if g.sku == group.sku]
                if len(compatible) < group.count:
                    table.append({"workload": kind, "plan": plan.plan.strategy, "plan_id": plan.plan.plan_id,
                                  "node": node.node_id, "status": "FAIL", "reason": "SKU_OR_SLOT"})
                    continue
                for index, cards in enumerate(combinations(compatible, group.count)):
                    physical = PlacementTemplate(((group.role, node.node_id, cards),), ())
                    bound = plan.bind(job, physical.bind(plan, state), state)
                    evidence = resolve_candidate_constraints(bound.allocation, state)
                    if evidence.checks:
                        raise ValueError("H3.9 small Oracle requires fully scoped certified simulation inputs")
                    claims = evidence.resource_claims()
                    report = evidence.result()
                    options[kind].append(Option(plan, node.node_id, tuple(g.gpu_id for g in cards), claims))
                    if index == 0:
                        table.append({"workload": kind, "plan": plan.plan.strategy, "plan_id": plan.plan.plan_id,
                                      "node": node.node_id, "status": report.status,
                                      "checks": [asdict(r) for r in report.checks if r.status != "PASS"]})
    return options, table


def fit(claims, limits, calendar, arrival, duration):
    """Earliest full continuous interval under a selected set of constraints."""
    left = {c.key: limits[c.key] - c.amount for c in claims}
    if any(v < 0 for v in left.values()):
        return None
    events = defaultdict(Counter)
    for start, end, occupied in calendar:
        if end <= arrival:
            continue
        for c in occupied:
            if c.key not in left or not c.amount:
                continue
            events[max(arrival, start)][c.key] -= c.amount
            events[end][c.key] += c.amount
    cursor = arrival
    for at, delta in sorted(events.items()):
        if cursor is not None and cursor + duration <= at:
            return cursor
        for key, change in delta.items():
            left[key] += change
        if any(v < 0 for v in left.values()):
            cursor = None
        elif cursor is None:
            cursor = at
    return cursor


def host_oversubscription(rows, capacities):
    changes = defaultdict(Counter)
    for start, end, claims in rows:
        for c in claims:
            if c.key.kind in HOST:
                changes[start][c.key] += c.amount
                changes[end][c.key] -= c.amount
    used, peak = Counter(), Counter()
    for _, row in sorted(changes.items()):
        used.update(row)
        for key in used:
            peak[key.kind] = max(peak[key.kind], used[key] - capacities[key])
    return {"cpu_m": peak[CPU], "host_ram_bytes": peak[RAM]}


def schedule(workload, capacities, options, *, relax=(), fixed=None):
    calendars = defaultdict(list)
    rows = []
    all_intervals = []
    for entry in workload.trace:
        best = None
        for option in options[entry.kind]:
            label = option.plan.plan.strategy
            if fixed is not None and label != fixed:
                continue
            claims = tuple(c for c in option.claims if c.key.kind not in relax)
            duration = option.plan.seconds * entry.job.remaining_optimizer_steps
            start = fit(claims, capacities, calendars[option.node], entry.arrival, duration)
            if start is None:
                continue
            rank = (start + duration, start, option.node, option.gpus, label)
            if best is None or rank < best[0]:
                best = (rank, option)
        if best is None:
            rows.append({"job_id": entry.job.job_id, "status": "INFEASIBLE_IN_REFERENCE"})
            continue
        (finish, start, node, cards, strategy), option = best
        calendars[node].append((start, finish, option.claims))
        all_intervals.append((start, finish, option.claims))
        rows.append({"job_id": entry.job.job_id, "arrival_s": entry.arrival, "start_s": start, "finish_s": finish,
                     "jct_s": finish - entry.arrival, "node": node, "gpus": cards, "strategy": strategy,
                     "plan_id": option.plan.plan.plan_id})
    metrics = {"completed": sum("finish_s" in r for r in rows), "host_excess": host_oversubscription(all_intervals, capacities)}
    if metrics["completed"] == len(rows):
        metrics.update(mean_jct_s=sum(r["jct_s"] for r in rows) / len(rows),
                       makespan_s=max(r["finish_s"] for r in rows) - min(r["arrival_s"] for r in rows))
    else:
        metrics.update(mean_jct_s=None, makespan_s=None)
    return {"metrics": metrics, "jobs": rows}


def pair_matrix(options, capacities):
    distinct = defaultdict(dict)
    for kind, entries in options.items():
        for o in entries:
            distinct[o.node][kind, o.plan.plan.strategy] = o
    features = []
    for node, shapes in sorted(distinct.items()):
        for ((ka, pa), a), ((kb, pb), b) in combinations(sorted(shapes.items()), 2):
            totals = Counter()
            for option in (a, b):
                for c in option.claims:
                    if c.key.kind in HOST:
                        totals[c.key] += c.amount
            count = len(a.gpus) + len(b.gpus)
            slots = sum(k.kind == GPU and k.node_id == node for k in capacities)
            gaps = {str(k): amount - capacities[k] for k, amount in totals.items() if amount > capacities[k]}
            if count > slots:
                gaps["GPU_SLOT"] = count - slots
            features.append({"node": node, "types": [ka, kb], "plans": [pa, pb], "gpus": count, "deficits": gaps})
        for (kind, plan), option in sorted(shapes.items()):
            count = 2 * len(option.gpus)
            slots = sum(k.kind == GPU and k.node_id == node for k in capacities)
            gaps = {str(c.key): 2 * c.amount - capacities[c.key] for c in option.claims
                    if c.key.kind in HOST and 2 * c.amount > capacities[c.key]}
            if count > slots:
                gaps["GPU_SLOT"] = count - slots
            features.append({"node": node, "types": [kind, kind], "plans": [plan, plan], "gpus": count, "deficits": gaps})
    return features


def lower_bound(workload, options, caps):
    minima = defaultdict(float)
    single = 0.
    begin = min(e.arrival for e in workload.trace)
    for entry in workload.trace:
        choices = [p for p in options[entry.kind] if all(c.amount <= caps[c.key] for c in p.claims)]
        if not choices:
            raise ValueError(f"No hard-feasible option for {entry.kind}")
        seconds = entry.job.remaining_optimizer_steps
        single = max(single, entry.arrival - begin + min(p.plan.seconds for p in choices) * seconds)
        for key in (GPU, CPU, RAM):
            minima[key] += min(p.plan.seconds * sum(c.amount for c in p.claims if c.key.kind == key)
                               for p in choices) * seconds
    totals = {k.value: minima[k] / sum(v for rk, v in caps.items() if rk.kind == k) for k in (GPU, CPU, RAM)}
    return {"single_job_s": single, "resource_area_s": totals,
            "makespan_lower_bound_s": max(single, *totals.values())}


def references(snapshot, workload):
    caps = snapshot.capacity_limits()
    options, table = materialize(snapshot, workload)
    refs = {
        "gpu_only": schedule(workload, caps, options, relax=HOST),
        "cpu_constrained": schedule(workload, caps, options, relax=(RAM,)),
        "ram_constrained": schedule(workload, caps, options, relax=(CPU,)),
        "joint_feasible_reference": schedule(workload, caps, options),
    }
    choices = sorted({p.plan.strategy for plans in workload.records.values() for p in plans})
    fixed = {name: schedule(workload, caps, options, fixed=name) for name in choices}
    full_fixed = [(r["metrics"]["mean_jct_s"], name) for name, r in fixed.items() if r["metrics"]["mean_jct_s"] is not None]
    return {"scope": "Offline full trace and bounded exact node GPU combinations; heuristic feasible schedules, not replays.",
            "solo_matrix": table, "pair_matrix": pair_matrix(options, caps),
            "reference_schedules": refs, "all_fixed_references": fixed, "best_known_fixed": min(full_fixed)[1] if full_fixed else None,
            "lower_bound": lower_bound(workload, options, caps)}, options
