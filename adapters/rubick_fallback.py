"""External, fixed-order feasible fallback for Rubick's common adapter."""
from dataclasses import dataclass
from itertools import chain
from math import isfinite
from time import perf_counter_ns


@dataclass(frozen=True, slots=True)
class FallbackConfig:
    max_candidates_per_job: int
    max_checks_per_round: int
    time_budget_ms: float | None

    def __post_init__(self):
        for value in (self.max_candidates_per_job, self.max_checks_per_round):
            if type(value) is not int or value < 1:
                raise ValueError("Fallback count limits must be positive integers")
        budget = self.time_budget_ms
        if budget is not None and (type(budget) not in (int, float) or not isfinite(budget) or budget < 0):
            raise ValueError("Fallback time must be finite and nonnegative or null")

    def expires_at(self, clock):
        return None if self.time_budget_ms is None else clock() + self.time_budget_ms * 1_000_000


def fallback_options(original, fast_plan, node_ids):
    """Try the original plan elsewhere, then the predeclared single-card plan."""
    nodes, plan = original["offered_nodes"], original["offered_plan"]
    first_node = nodes[0] if nodes else None
    if plan and plan[0] != fast_plan:
        for node in node_ids:
            if node != first_node:
                yield plan[0], node
        if first_node is not None:
            yield fast_plan, first_node
    for node in node_ids:
        if node != first_node:
            yield fast_plan, node


def feasible_fallback(config, decisions, active, accepted, offers, node_ids, admit, *,
                      checked=None, clock=perf_counter_ns):
    """Run after all native proposals were tried. Always keep the first feasible result."""
    deadline = config.expires_at(clock)
    # Failed choices remain failures as reservations consume resources. An actual release
    # invalidates the remembered sweep in the episode, so newly feasible options can be revisited.
    checked = {} if checked is None else checked
    for key in accepted:
        checked.pop(key, None)
    original = {decision["job"]: decision for decision in decisions}
    rejected = (d["job"] for d in decisions if d["status"].startswith("REJECTED"))
    unoffered = (key for key in active if original[key]["status"] == "POLICY_NO_OFFER")

    starts, attempts, per_job_limits = [], [], []
    exhaustion = None
    visited_jobs = visited_candidates = seen_skips = 0
    for key in chain(rejected, unoffered):
        visited_jobs += 1
        if deadline is not None and clock() >= deadline:
            exhaustion = "ROUND_TIME"
            break
        if key in accepted:
            continue
        entry = active[key]
        fast = offers[entry.kind][1]["id"]
        seen = checked.setdefault(key, set())
        job_checks = 0
        for plan, node in fallback_options(original[key], fast, node_ids):
            visited_candidates += 1
            if deadline is not None and clock() >= deadline:
                exhaustion = "ROUND_TIME"
                break
            if (plan, node) in seen:
                seen_skips += 1
                continue
            if len(attempts) >= config.max_checks_per_round:
                exhaustion = "ROUND_CHECKS"
                break
            if job_checks >= config.max_candidates_per_job:
                per_job_limits.append(key)
                break
            decision, allocation = admit(entry, plan, node)
            seen.add((plan, node))
            job_checks += 1
            attempts.append({"job": key, "node": f"n{node}", "plan": plan, **decision})
            if allocation is not None:
                checked.pop(key, None)
                accepted[key] = allocation
                starts.append((entry.job, allocation))
                break
        if exhaustion:
            break
    return starts, {"checks": len(attempts), "successes": len(starts), "attempts": attempts,
                    "job_limit_hits": per_job_limits, "round_exhaustion": exhaustion,
                    "visited_jobs": visited_jobs, "visited_candidates": visited_candidates, "seen_skips": seen_skips,
                    "retry_needed": bool(exhaustion or per_job_limits)}
