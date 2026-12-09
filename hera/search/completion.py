"""Bounded, local comparison in units of predicted completion seconds."""
from collections import defaultdict
from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush
from itertools import count, islice
from math import inf

from hera.index import NodeResourceIndex
from hera.ledger.indexed import ResourceStateSummary
from hera.models import Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import FeasibilityStatus, ResourceKind
from hera.search.placement import PlacementAudit, placements


@dataclass(frozen=True, slots=True)
class CompletionLimits:
    candidates: int = 4
    waiting: int = 8
    plans: int = 2
    known_releases: int = 8
    events_per_trial: int = 12
    checks_per_job: int = 112

    def __post_init__(self):
        for field, maximum in (("candidates", 4), ("waiting", 8), ("plans", 2), ("known_releases", 8),
                               ("events_per_trial", 12), ("checks_per_job", 112)):
            if type(value := getattr(self, field)) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{field} must be between 1 and {maximum}")
        if self.candidates < 3:
            raise ValueError("Keep room for fastest, legacy, and low-resource representatives")


@dataclass(frozen=True, slots=True)
class ReleasePrediction:
    owner: str
    at: float
    claims: tuple


class ForecastLimit(Exception):
    """A trial or its budget ended before all sampled waiting jobs could be placed."""


class ForecastChecks:
    def __init__(self, budget, limit):
        self.budget = budget
        self.limit = limit
        self.static = self.dynamic = self.events = 0
        self.static_requests = self.static_cache_hits = self.static_placement_visits = 0
        self.dynamic_visits = self.dynamic_failure_hits = 0

    def guard(self):
        if not self.budget.available():
            raise ForecastLimit(next(reason for reason in ("ROUND_EVALUATIONS", "ROUND_TIME",
                                                            "JOB_EVALUATIONS", "JOB_TIME")
                                     if reason in self.budget.reasons))

    def check(self, *, static=False):
        self.guard()
        if self.static + self.dynamic >= self.limit:
            raise ForecastLimit("SHADOW_CHECK_LIMIT")
        self.budget.consume()
        if static:
            self.static += 1
        else:
            self.dynamic += 1


def footprint(claims):
    """Lexicographic units for representative selection only, never added across resources."""
    return tuple(sum(c.amount for c in claims if c.key.kind == kind and
                     (kind == ResourceKind.GPU_SLOT or c.key.domain_id is None))
                 for kind in (ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM))


def _plan_footprint(template):
    amounts = ((r.cpu.demand(Unit.MILLICORES), r.ram.demand(Unit.RAM_BYTES), g.count)
               for r, g in zip(template.ranks, template.plan.gpu.groups, strict=True))
    ranks = [(cpu if cpu is not None else inf, ram if ram is not None else inf, n) for cpu, ram, n in amounts]
    return (template.plan.gpu.count, sum(cpu*n for cpu, _, n in ranks), sum(ram*n for _, ram, n in ranks),
            template.seconds, template.fingerprint)


class CompletionObjective:
    def __init__(self, inventory, catalog, limits, *, deduplicate=False, fallback_status="LEGACY_FALLBACK"):
        self.catalog = catalog
        self.limits = limits
        self.deduplicate = deduplicate
        self.fallback_status = fallback_status
        self.empty = ResourceStateSummary(replace(inventory, allocations=()))
        self.index = NodeResourceIndex(self.empty, (p for plans in catalog.full.values() for p in plans))

    def compare(self, current, finalists, budget, state, now, waiting, releases, *, sample=False, sample_changed=False):
        checks = ForecastChecks(budget, self.limits.checks_per_job)
        costs = []
        reason = None
        base = chosen = finalists[1]  # Already feasible under the current state.
        unique = dict((item.key, item) for item in finalists)
        try:
            if not waiting:
                chosen = finalists[0]
                status = "OWN_COMPLETION"
            elif len(unique) == 1:
                status = "ONE_FEASIBLE_OPTION"
            else:
                checks.guard()
                static = {} if self.deduplicate else None
                options = [(job, self._options(job, checks, static)) for job in waiting]
                for picked in unique.values():
                    duration = current.remaining_optimizer_steps * picked.instance.iteration_seconds
                    forecasts, plans = self._trial(picked.claims, duration, state, now, options, releases, checks,
                                                    record_plans=sample or sample_changed)
                    costs.append((duration + sum(forecasts.values()), picked, forecasts, plans))
                checks.guard()
                _, chosen, _, _ = min(costs, key=lambda pair: (pair[0], pair[1].rank))
                status = "COMPARED"
        except ForecastLimit as error:
            status, reason = self.fallback_status, str(error)
        audit = {"status": status, "reason": reason, "waiters": len(waiting),
                 "shortlist": len(unique), "scored_options": len(costs),
                 "known_releases": min(len(releases), self.limits.known_releases),
                 "release_view_truncated": len(releases) > self.limits.known_releases,
                 "selected_plan": chosen.instance.template.plan.strategy,
                 "changed_from_base": chosen.key != base.key}
        if sample:
            audit["waiter_ids"] = [job.job_id for job in waiting]
            audit["options"] = [{"plan": item.instance.template.plan.strategy, "placement": item.key[0],
                                 "own_s": current.remaining_optimizer_steps * item.instance.iteration_seconds,
                                 "score_s": value, "waiter_completion_s": forecasts, "waiter_plans": plans}
                                for value, item, forecasts, plans in costs]
        if sample_changed and status == "COMPARED" and audit["changed_from_base"]:
            base_cost = next(value for value, candidate, _, _ in costs if candidate.key == base.key)
            score, _, finishes, predicted = next(row for row in costs if row[1].key == chosen.key)
            audit["changed_prediction"] = {
                "base_plan": base.instance.template.plan.strategy, "base_placement": base.key[0], "base_score_s": base_cost,
                "selected_plan": chosen.instance.template.plan.strategy, "selected_placement": chosen.key[0],
                "score_s": score, "waiter_completion_s": finishes, "waiter_plans": predicted,
            }
        return chosen, audit, checks

    def _options(self, job, checks, static):
        checks.guard()
        budget = checks.budget
        cfg = budget.manager.config
        plans = [p for p in self.catalog.for_job(job, pareto=cfg.pareto)[:min(cfg.max_plans_per_workload or 16, 16)]
                 if p.seconds is not None]
        if not plans:
            raise ForecastLimit("WAITING_STEP_TIME_UNAVAILABLE")
        fastest = plans[0]
        cheaper = min((p for p in plans if p is not fastest), default=None, key=_plan_footprint)
        retained = (fastest, cheaper)[:self.limits.plans]
        options = []
        for plan in retained:
            if plan is None:
                continue
            if static is not None:
                checks.guard()
            checks.static_requests += 1
            # The template fingerprint binds the full plan, rank/link requirements, and placement applicability.
            key = self.empty.topology_revision, plan.fingerprint
            if static is not None and key in static:
                checks.static_cache_hits += 1
                cached, remaining = static[key]
            else:
                cached, remaining = [], self._placements(job, plan, checks)
                if static is not None:
                    static[key] = (cached, remaining)
            options.append((plan, cached, remaining))
        return options

    def _placements(self, job, plan, checks):
        budget = checks.budget
        cfg = budget.manager.config
        checks.guard()
        candidates = placements(plan, self.index, budget, PlacementAudit(), exact_gpu_sets=True,
                                node_limit=min(cfg.max_nodes_per_candidate or 16, 16))
        for physical in islice(candidates, min(cfg.max_placements_per_plan or 8, 8)):
            if self.deduplicate:
                checks.guard()
            else:
                checks.check(static=True)
            checks.static_placement_visits += 1
            rough = physical.bind(plan, self.empty)
            candidate = plan.bind(job, rough, self.empty)
            if candidate is None:
                continue
            if self.deduplicate:
                checks.check(static=True)
            report = JointPlacementOptimizer.evaluate(candidate.allocation, self.empty)
            if report.status == FeasibilityStatus.PASS:
                yield report.claims

    def _trial(self, current_claims, duration, state, now, options, releases, checks, *, record_plans=False):
        limits = state.capacity_limits()
        used = state.usage()
        delta = defaultdict(int)
        failed = {} if self.deduplicate else None
        releases_by_key = defaultdict(int)
        serial = count()

        def apply(claims, direction):
            for claim in claims:
                delta[claim.key] += direction * claim.amount
                if failed is not None and direction < 0 and claim.amount:
                    releases_by_key[claim.key] += 1

        def try_start(job, plans, at):
            for profile, cached, remaining in plans:
                for claims in cached:
                    if fits(claims):
                        return at + job.remaining_optimizer_steps * profile.seconds, claims, profile
                for claims in remaining:
                    cached.append(claims)
                    if fits(claims):
                        return at + job.remaining_optimizer_steps * profile.seconds, claims, profile
            return None

        def fits(claims):
            # Static PASS certified all bound domains and links. Only occupancy changes in a trial.
            if failed is None:
                checks.check()
                checks.dynamic_visits += 1
                return all(used.get(c.key, 0) + delta[c.key] + c.amount <= limits[c.key] for c in claims)
            checks.guard()
            previous = failed.get(claims)
            if previous is not None and all(releases_by_key[k] == version for k, version in previous):
                checks.dynamic_visits += 1
                checks.dynamic_failure_hits += 1
                return False
            checks.check()
            checks.dynamic_visits += 1
            blocked = tuple((c.key, releases_by_key[c.key]) for c in claims
                            if used.get(c.key, 0) + delta[c.key] + c.amount > limits[c.key])
            if blocked:
                failed[claims] = blocked
                return False
            failed.pop(claims, None)
            return True

        apply(current_claims, 1)
        kept = releases[:self.limits.known_releases]
        boundary = releases[self.limits.known_releases].at - now if len(releases) > len(kept) else inf
        events = [(row.at - now, next(serial), row.claims) for row in kept]
        events.append((duration, next(serial), current_claims))
        heapify(events)
        waiting = options
        completions = {}
        selected_plans = {} if record_plans else None
        at = 0.
        processed = 0
        while waiting:
            checks.guard()
            unresolved = []
            for job, plans in waiting:
                found = try_start(job, plans, at)
                if found is None:
                    unresolved.append((job, plans))
                else:
                    done, claims, profile = found
                    completions[job.job_id] = done
                    if selected_plans is not None:
                        selected_plans[job.job_id] = {"plan": profile.plan.strategy, "plan_id": profile.plan.plan_id,
                                                      "gpu_count": profile.plan.gpu.count, "start_s": at}
                    apply(claims, 1)
                    heappush(events, (done, next(serial), claims))
            if not unresolved:
                return completions, selected_plans
            if not events or events[0][0] >= boundary:
                raise ForecastLimit("RELEASE_VIEW_TRUNCATED" if boundary < inf else "WAITING_PLACEMENT_UNRESOLVED")
            at = events[0][0]
            while events and events[0][0] == at:
                checks.guard()
                if processed >= self.limits.events_per_trial:
                    raise ForecastLimit("PREDICTION_EVENT_LIMIT")
                _, _, claims = heappop(events)
                checks.events += 1
                processed += 1
                apply(claims, -1)
            waiting = unresolved
        return completions, selected_plans
