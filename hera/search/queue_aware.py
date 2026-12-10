"""Bounded beam search over completion calendars for currently queued jobs."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import inf, isfinite

from hera.index import NodeResourceIndex
from hera.ledger.indexed import ResourceStateSummary
from hera.models import Unit
from hera.resources import FeasibilityStatus, check_candidate_feasibility
from hera.search.placement import PlacementAudit, placements


@dataclass(frozen=True, slots=True)
class QueueAwareLimits:
    waiting: int = 32
    plans_per_job: int = 2
    combinations: int = 256
    beam_width: int = 4
    placements_per_plan: int = 8
    known_releases: int = 32

    def __post_init__(self):
        caps = {"waiting": 32, "plans_per_job": 2, "combinations": 256, "beam_width": 8,
                "placements_per_plan": 8, "known_releases": 32}
        for field, bound in caps.items():
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= bound:
                raise ValueError(f"{field} must be in 1..{bound}")


class PredictionIncomplete(Exception):
    pass


@dataclass(frozen=True, slots=True)
class PlacementOption:
    template: object
    physical: object
    claims: tuple


@dataclass(frozen=True, slots=True)
class Interval:
    start: float
    end: float
    claims: tuple
    option: PlacementOption | None = None


@dataclass(frozen=True, slots=True)
class Beam:
    cost: float
    intervals: tuple
    order: tuple


def check_time(budget):
    if not budget.available():
        raise PredictionIncomplete(next(k for k in ("ROUND_TIME", "ROUND_EVALUATIONS", "JOB_TIME", "JOB_EVALUATIONS")
                                        if k in budget.reasons))


def earliest_fit(claims, duration, limits, persistent, calendar, budget):
    """Find the first continuous interval that fits every touched resource key."""
    residual = {c.key: limits[c.key] - persistent.get(c.key, 0) - c.amount for c in claims}
    if any(value < 0 for value in residual.values()):
        return None
    changes = defaultdict(lambda: defaultdict(int))
    for row in calendar:
        check_time(budget)
        for c in row.claims:
            if c.key in residual and c.amount:
                changes[row.start][c.key] -= c.amount
                changes[row.end][c.key] += c.amount
    start = 0.
    for at, delta in sorted(changes.items()):
        check_time(budget)
        if start is not None and start + duration <= at:
            return start
        for key, change in delta.items():
            residual[key] += change
        if any(value < 0 for value in residual.values()):
            start = None
        elif start is None:
            start = at
    return start


def footprint(template):
    parent = template.parent_cpu_budget
    bounds = [0 if parent is None else parent.demand(Unit.PARENT_CPU_BUDGET_BASIS_POINTS)]
    for unit, attr in ((Unit.MILLICORES, "cpu"), (Unit.RAM_BYTES, "ram")):
        values = [(getattr(rank, attr).demand(unit), group.count)
                  for rank, group in zip(template.ranks, template.plan.gpu.groups, strict=True)]
        bounds.append(sum(v * count for v, count in values) if all(v is not None for v, _ in values) else None)
    return (template.plan.gpu.count, *(inf if b is None else b for b in bounds), template.seconds, template.fingerprint)


class QueueAwarePlanSelector:
    """Plan the same ordered waiting window in each shadow branch; commit no shadow lease."""

    def __init__(self, inventory, catalog, limits):
        self.limits = limits
        self.catalog = catalog
        self.empty = ResourceStateSummary(replace(inventory, allocations=()))
        self.index = NodeResourceIndex(self.empty, (p for plans in catalog.full.values() for p in plans))

    def _options(self, job, budget, cache, audit):
        check_time(budget)
        settings = budget.manager.config
        count = settings.max_plans_per_workload
        plans = [t for t in self.catalog.for_job(job, pareto=settings.pareto)[:count] if t.seconds is not None]
        if not plans:
            raise PredictionIncomplete("UNKNOWN_PLAN_TIME_OR_MENU")
        fastest = plans[0]
        leaner = min(plans[1:], default=None, key=footprint)
        for template in (fastest, leaner)[:self.limits.plans_per_job]:
            if template is None:
                continue
            check_time(budget)
            if template.fingerprint not in cache:
                route_audit = PlacementAudit()
                options = []
                for physical in placements(template, self.index, budget, route_audit, exact_gpu_sets=True):
                    if len(options) >= self.limits.placements_per_plan:
                        break
                    check_time(budget)
                    allocation = template.bind(job, physical.bind(template, self.empty), self.empty)
                    if allocation is None:
                        continue
                    report = check_candidate_feasibility(allocation.allocation, self.empty)
                    budget.consume()
                    audit["static_checks"] += 1
                    if report.status == FeasibilityStatus.PASS:
                        options.append(PlacementOption(template, physical, report.claims))
                cache[template.fingerprint] = tuple(options)
            else:
                audit["static_hits"] += 1
            check_time(budget)
            if cache[template.fingerprint]:
                yield cache[template.fingerprint]

    def select(self, now, entries, state, releases, manager, head_budget):
        """Return only current-time launches from the best complete, comparable beam."""
        audit = {"status": "FALLBACK", "reason": "", "waiting": len(entries), "released_forecasts": len(releases),
                 "static_checks": 0, "static_hits": 0, "capacity_checks": 0, "combinations": 0}
        try:
            return self._beam(now, entries, state, releases, manager, head_budget, audit), audit
        except PredictionIncomplete as reason:
            audit["reason"] = str(reason)
            return None, audit

    def _beam(self, now, entries, state, releases, manager, head_budget, audit):
        if len(releases) > self.limits.known_releases:
            raise PredictionIncomplete("RELEASE_VIEW_LIMIT")
        persistent = dict(state.usage())
        initial = []
        for row in releases:
            if row.at <= now:
                raise PredictionIncomplete("STALE_RELEASE_TIME")
            initial.append(Interval(0., row.at - now, row.claims))
            for c in row.claims:
                persistent[c.key] = persistent.get(c.key, 0) - c.amount
                if persistent[c.key] < 0:
                    raise RuntimeError("Known releases do not reconcile with current resource usage")
        beams = (Beam(sum(row.end for row in initial), (), ()),)
        capacity = state.capacity_limits()
        cache = {}
        for i, entry in enumerate(entries):
            budget = head_budget if i == 0 else manager.start_job()
            menus = tuple(self._options(entry.job, budget, cache, audit))
            expanded = []
            for beam in beams:
                calendar = (*initial, *beam.intervals)
                for options in menus:
                    if audit["combinations"] >= self.limits.combinations:
                        raise PredictionIncomplete("COMBINATION_LIMIT")
                    audit["combinations"] += 1
                    duration = options[0].template.seconds * entry.job.remaining_optimizer_steps
                    selected = None
                    for place_index, option in enumerate(options):
                        check_time(budget)
                        start = earliest_fit(option.claims, duration, capacity, persistent, calendar, budget)
                        budget.consume()
                        audit["capacity_checks"] += 1
                        if start is None:
                            continue
                        finish = start + duration
                        if not isfinite(finish):
                            raise PredictionIncomplete("UNKNOWN_PREDICTED_DURATION")
                        signature = (finish, start, option.template.fingerprint, place_index)
                        if selected is None or signature < selected[0]:
                            selected = (signature, Interval(start, finish, option.claims, option))
                        if start == 0.:
                            break  # Earlier placement is impossible. Ordering is deterministic.
                    if selected:
                        signature, interval = selected
                        expanded.append(Beam(beam.cost + interval.end, (*beam.intervals, interval),
                                             (*beam.order, signature)))
            check_time(budget)
            if not expanded:
                raise PredictionIncomplete("NO_CERTIFIED_SHADOW_COMPLETION")
            beams = tuple(sorted(expanded, key=lambda b: (b.cost, b.order))[:self.limits.beam_width])
        best = beams[0]
        now_launches = {entry.job.job_id: item.option for entry, item in zip(entries, best.intervals, strict=True)
                        if item.start == 0.}
        audit.update(status="COMPARED", predicted_sum_completion_s=best.cost, beam_survivors=len(beams),
                     launches=len(now_launches))
        return now_launches
