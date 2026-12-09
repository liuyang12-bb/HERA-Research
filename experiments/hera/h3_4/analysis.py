"""Hard-gate witnesses and interval metrics derived from the shared executor."""
from collections import Counter, defaultdict
from dataclasses import asdict
from math import isclose

from experiments.hera.h2_9_2.resource_replay import instance_on
from hera.ledger.indexed import IndexedResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKind


OCCUPANCY = ("running_jobs", "gpu_count", "cpu_m", "host_ram_bytes")
RESOURCE_INTEGRALS = (ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM)


def host_witnesses(snapshot, catalog, trace):
    records = {}
    for plan in catalog.for_job(trace[0].job, pareto=False):
        label = plan.plan.strategy.rsplit("/", 1)[-1]
        records[label] = plan
    shapes = (("published-1gpu",), ("published-2gpu",), ("lean-simulated",),
              ("published-1gpu", "published-1gpu"), ("published-1gpu", "lean-simulated"),
              ("lean-simulated", "lean-simulated"))
    rows = []
    for node in snapshot.nodes:
        for combo in shapes:
            gate = IndexedResourceLedger(snapshot)
            checks, claims = [], []
            for name, entry in zip(combo, trace):
                with gate.read() as state:
                    candidate = instance_on(state, records[name], entry.job, node)
                    if candidate is None:
                        checks.append({"status": "FAIL", "checks": [{"subject": "GPU_SLOT"}]})
                        break
                    report = JointPlacementOptimizer.evaluate(candidate.allocation, state)
                    checks.append({"status": report.status, "checks": [asdict(c) for c in report.checks if c.status != "PASS"]})
                    if report.status != "PASS":
                        break
                    saved = gate.reserve_and_commit(candidate.allocation, state.generation)
                    claims.extend({"kind": claim.key.kind, "amount": claim.amount} for claim in saved.claims)
            rows.append({"node": node.node_id, "plans": combo, "admitted": len(checks) == len(combo) and
                         all(check["status"] == "PASS" for check in checks), "checks": checks, "accepted_claims": claims})
    return rows


def archive_cohort(case):
    """Build a piecewise-constant reservation series and cross-check executor accounting."""
    clock_end = case["integral_observation_end_s"]
    starts, plans, delta = Counter(), Counter(), defaultdict(Counter)
    delta[0.]
    delta[clock_end]
    for job in case["jobs"]:
        arrived, start, end = (job[k] for k in ("arrival_s", "start_s", "completion_s"))
        job["execution_s"] = end - start if end is not None else None
        if end is not None:
            assert isclose(job["jct_s"], job["waiting_s"] + job["execution_s"], rel_tol=1e-12)
            assert isclose(job["jct_s"], end - arrived, rel_tol=1e-12)
        if start is None:
            continue
        starts[start] += 1
        allocation = job["allocation"]
        plans[allocation["plan"].rsplit("/", 1)[-1]] += 1
        amounts = {"running_jobs": 1, **{k: allocation[k] for k in OCCUPANCY[1:]}}
        for key, amount in amounts.items():
            delta[start][key] += amount
            if end is not None:
                delta[end][key] -= amount
    events = []
    counts, integrals = Counter(), Counter()
    last = 0.
    for at, change in sorted(delta.items()):
        for key in OCCUPANCY:
            integrals[key] += (at - last) * counts[key]
            counts[key] += change[key]
            assert counts[key] >= 0
        events.append({"at_s": at, **{k: counts[k] for k in OCCUPANCY}})
        last = at
    for key, kind in zip(OCCUPANCY[1:], RESOURCE_INTEGRALS, strict=True):
        assert isclose(integrals[key], case["raw_reservation_integrals"][str(kind)], rel_tol=1e-12, abs_tol=1e-8)
    case["cohort"] = {"first_start_s": min(starts, default=None), "first_wave_jobs": starts[min(starts)] if starts else 0,
                      "started_at_zero": starts[0.], "plan_counts": dict(plans),
                      "peak": {key: max(row[key] for row in events) for key in OCCUPANCY},
                      "occupancy_events": events, "gpu_seconds": integrals["gpu_count"],
                      "cpu_millicore_seconds": integrals["cpu_m"],
                      "host_ram_byte_seconds": integrals["host_ram_bytes"]}


def theoretical_reference(published_single_step, steps):
    t = published_single_step * steps
    return {"T_s": t,
            "public_best": {"mean_jct_s": 2*t, "makespan_s": 3*t, "wave_sizes": [4, 4, 4], "gpu_seconds": 12*t},
            "lean_packed": {"mean_jct_s": 5*t/3, "makespan_s": 2.5*t, "wave_sizes": [8, 4], "gpu_seconds": 15*t},
            "mean_jct_and_makespan_reduction": 1/6,
            "interpretation": "hypotheses for cpu-pressure and ram-pressure only; raw replay is separate"}
