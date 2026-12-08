"""Queue-aware ranking over the unchanged H2.2 feasibility evaluations."""

from collections import defaultdict
from dataclasses import dataclass

from hera.ledger import NodeResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKind
from hera.scheduler import Scheduler
from hera.scheduler.policies import HeraJointPolicy, RankedChoice, Score, _gpu_key


HOST_KINDS = (ResourceKind.CPU, ResourceKind.HOST_RAM)


@dataclass(frozen=True, slots=True)
class Demand:
    label: str
    options: tuple
    weight: float
    family: str


@dataclass(frozen=True, slots=True)
class Assessment:
    demand: Demand
    feasible: tuple
    unknown: int

    @property
    def known(self):
        return bool(self.feasible) or not self.unknown


def available_parent_claims(report):
    return (claim for claim in report.claims if claim.key.kind in HOST_KINDS and claim.key.domain_id is None)


def envelope_prices(snapshot, reports, *, min_free_gpus):
    """Binary price gates for the supplied, currently feasible demand envelope."""
    capacities = snapshot.capacity_limits()
    usage = snapshot.usage()
    free_cards = {node.node_id: sum(snapshot.gpu_owner(gpu.gpu_id) is None and gpu.sku is not None
                                    for gpu in node.gpus) for node in snapshot.nodes}
    maxima = {}
    for report in reports:
        if report.status != "PASS":
            continue
        cards = defaultdict(int)
        for claim in report.claims:
            if claim.key.kind == ResourceKind.GPU_SLOT:
                cards[claim.key.node_id] += claim.amount
        for claim in available_parent_claims(report):
            key = claim.key
            per_card = claim.amount / cards[key.node_id]
            maxima[key] = max(per_card, maxima.get(key, per_card))
    gates = {}
    for key, per_card in maxima.items():
        gpu_slots = free_cards[key.node_id]
        free = capacities[key] - usage.get(key, 0)
        upper = gpu_slots * per_card
        gates[key] = {"price_multiplier": float(gpu_slots >= min_free_gpus and upper > free),
                      "free_gpu_slots": gpu_slots, "residual": free,
                      "max_claim_per_gpu": per_card, "concurrent_envelope": upper}
    return gates


def _assessment(demand, snapshot):
    reports = [(option, JointPlacementOptimizer.evaluate(option.allocation, snapshot)) for option in demand.options]
    return Assessment(demand, tuple((option, report) for option, report in reports if report.status == "PASS"),
                      sum(report.status == "UNKNOWN" for _, report in reports))


def _host_domains(report, subjects):
    if report.status != "FAIL":
        return set()
    issues = [check for check in report.checks if check.status != "PASS"]
    if not issues or any(check.status != "FAIL" or check.code != "CAPACITY_EXCEEDED"
                         or check.subject not in subjects for check in issues):
        return set()
    return {subjects[check.subject] for check in issues}


def opportunity_losses(assessments, after, subjects):
    denominators, host, forecast_loss = defaultdict(float), defaultdict(float), 0.0
    details = []
    for item in assessments:
        demand = item.demand
        if item.known:
            denominators[demand.family] += demand.weight
        if not item.feasible:
            if item.unknown:
                details.append({"demand": demand.label, "family": demand.family, "state": "UNKNOWN_BEFORE"})
            continue
        reports = [JointPlacementOptimizer.evaluate(option.allocation, after) for option, _ in item.feasible]
        if any(report.status == "PASS" for report in reports):
            continue
        if item.unknown or any(report.status == "UNKNOWN" for report in reports):
            details.append({"demand": demand.label, "family": demand.family, "state": "UNKNOWN_LOSS"})
            continue
        domains = set().union(*(_host_domains(report, subjects) for report in reports))
        if demand.family == "probe":
            forecast_loss += demand.weight
        for key in domains:
            host[demand.family, key] += demand.weight
        details.append({"demand": demand.label, "family": demand.family, "state": "BLOCKED",
                        "host_domains": sorted(str(key) for key in domains)})
    multipliers = defaultdict(float)
    for (family, key), loss in host.items():
        multipliers[key] = max(multipliers[key], loss / denominators[family])
    return multipliers, forecast_loss / denominators["probe"] if denominators["probe"] else 0.0, details


class QueueScheduler(Scheduler):
    """Pass only the current round's arrived job pools to opt-in ranking policies."""

    def schedule(self, snapshot, jobs, candidates):
        jobs = tuple(jobs)
        self.policy.set_round(jobs, candidates)
        return super().schedule(snapshot, jobs, candidates)


class OpportunityCostPolicy:
    def __init__(self, config, forecast, *, mode, min_free_gpus):
        if mode not in ("PressureGated", "OpportunityAware"):
            raise ValueError("Unknown opportunity cost policy")
        self.name = mode
        self.config = config
        self.forecast = forecast
        self.min_free_gpus = min_free_gpus
        self.round_jobs = ()
        self.pools = {}
        self.last_explanations = {}

    def set_round(self, jobs, candidates):
        self.round_jobs = jobs
        self.pools = candidates

    def _known_demands(self, job, snapshot):
        active = {lease.owner_id for lease in snapshot.allocations if lease.state.active}
        waiting = (Demand(peer.job_id, tuple(
            option for option in self.pools.get(peer.job_id, ())
            if option.iteration_seconds is not None
        ), 1.0, "queue") for peer in self.round_jobs if peer.job_id != job.job_id and peer.job_id not in active)
        probes = (Demand(demand.label, demand.alternatives, demand.weight, "probe") for demand in self.forecast.pool)
        return [_assessment(demand, snapshot) for demand in (*waiting, *probes) if demand.options]

    def rank(self, snapshot, job, evaluations):
        self.last_explanations = {}
        eligible = [item for item in evaluations if item.eligible]
        if not eligible or not job.remaining_optimizer_steps:
            return ()
        capacity = snapshot.capacity_limits()
        parents = {(key.kind, key.node_id): key for key in capacity
                   if key.kind in HOST_KINDS and key.domain_id is None}
        subjects = {str(key): parents[key.kind, key.node_id] for key in capacity if key.kind in HOST_KINDS}
        horizon = self.config.horizon_seconds
        fastest = min(item.option.iteration_seconds * job.remaining_optimizer_steps for item in eligible)
        assess = self._known_demands(job, snapshot)
        reports = [item.feasibility for item in eligible] + [rep for entry in assess for _, rep in entry.feasible]
        gates = (envelope_prices(snapshot, reports, min_free_gpus=self.min_free_gpus)
                 if self.name == "PressureGated" else {})
        ranked = []
        for item in eligible:
            seconds = item.option.iteration_seconds * job.remaining_optimizer_steps
            detail = {"service_seconds": seconds, "fastest_service_seconds": fastest,
                      "maximum_extra_service_seconds": horizon, "visible_queue_demands": [
                          entry.demand.label for entry in assess if entry.demand.family == "queue"
                      ]}
            self.last_explanations[item.option.candidate_id] = detail
            if seconds > fastest + horizon:
                detail["excluded"] = "ESTIMATED_SERVICE_REGRET_LIMIT"
                continue
            ledger = NodeResourceLedger(snapshot)
            ledger.reserve(item.option.allocation, snapshot.generation)
            opportunity, loss, blockers = opportunity_losses(assess, ledger.snapshot(), subjects)
            accounts, host_costs = {}, dict.fromkeys(HOST_KINDS, 0.0)
            for claim in available_parent_claims(item.feasibility):
                key = claim.key
                if self.name == "PressureGated":
                    multiplier = gates[key]["price_multiplier"]
                    accounts[str(key)] = gates[key]
                else:
                    multiplier = opportunity.get(key, 0.0)
                    accounts[str(key)] = {"price_multiplier": multiplier}
                host_costs[key.kind] += multiplier * claim.amount / capacity[key] if claim.amount else 0.0
            weights = self.config.weights
            bw = HeraJointPolicy._pressure(item.feasibility, capacity)[ResourceKind.BANDWIDTH]
            score = Score(min(1.0, horizon / seconds), weights.cpu * host_costs[ResourceKind.CPU],
                          weights.ram * host_costs[ResourceKind.HOST_RAM], weights.bandwidth * bw,
                          weights.fragmentation * loss, 0.0)
            detail.update({"host_price": accounts, "demand_changes": blockers, "probe_blocking_loss": loss})
            ranked.append(RankedChoice(item, score))
        return tuple(sorted(ranked, key=lambda item: (-item.score.total, _gpu_key(item.evaluation))))
