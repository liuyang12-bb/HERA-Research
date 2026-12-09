"""External, fixed-order feasible fallback for Rubick's common adapter."""
from dataclasses import dataclass
from itertools import chain
from math import isfinite
from time import perf_counter_ns


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    max_candidates_per_job: int
    max_checks_per_round: int
    time_budget_ms: float

    def __post_init__(self):
        for value in (self.max_candidates_per_job, self.max_checks_per_round):
            if type(value) is not int or value < 1:
                raise ValueError("Fallback count limits must be positive integers")
        if type(self.time_budget_ms) not in (int, float) or not isfinite(self.time_budget_ms) or self.time_budget_ms < 0:
            raise ValueError("Fallback time must be finite and nonnegative")


def fallback_options(original, fast_plan, node_ids):
    """Try the original plan elsewhere, then the predeclared single-card plan."""
    nodes, plan = original["offered_nodes"], original["offered_plan"]
    first_node = nodes[0] if nodes else None
    if plan and plan[0] != fast_plan:
        for node in node_ids:
            if node != first_node:
                yield plan[0], node
        yield fast_plan, first_node
    for node in node_ids:
        if node != first_node:
            yield fast_plan, node


def feasible_fallback(config, decisions, active, accepted, offers, node_ids, admit, *, clock=perf_counter_ns):
    """Run after all native proposals were tried. Always keep the first feasible result."""
    started_at = clock()
    original = {decision["job"]: decision for decision in decisions}
    rejected = (d["job"] for d in decisions if d["status"].startswith("REJECTED"))
    unoffered = (key for key in active if original[key]["status"] == "POLICY_NO_OFFER")

    starts, attempts, per_job_limits = [], [], []
    exhaustion = None
    for key in chain(rejected, unoffered):
        if key in accepted:
            continue
        entry = active[key]
        fast = offers[entry.kind][1]["id"]
        for index, (plan, node) in enumerate(fallback_options(original[key], fast, node_ids)):
            if len(attempts) >= config.max_checks_per_round:
                exhaustion = "ROUND_CHECKS"
                break
            if clock() - started_at >= config.time_budget_ms * 1_000_000:
                exhaustion = "ROUND_TIME"
                break
            if index >= config.max_candidates_per_job:
                per_job_limits.append(key)
                break
            decision, allocation = admit(entry, plan, node)
            attempts.append({"job": key, "node": f"n{node}", "plan": plan, **decision})
            if allocation is not None:
                accepted[key] = allocation
                starts.append((entry.job, allocation))
                break
        if exhaustion:
            break
    return starts, {"checks": len(attempts), "successes": len(starts), "attempts": attempts,
                    "job_limit_hits": per_job_limits, "round_exhaustion": exhaustion}
