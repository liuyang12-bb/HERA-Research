"""Measure lost gang-placement options on an ex-ante demand pool."""

from dataclasses import dataclass
from math import isfinite

from hera.candidates import GeneratedCandidate
from hera.ledger import NodeResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.resources import FeasibilityStatus, ResourceKind, ResourceSnapshot


@dataclass(frozen=True, slots=True)
class ForecastDemand:
    label: str
    alternatives: tuple[GeneratedCandidate, ...]
    weight: float = 1.0
    equivalent_candidate_ids: frozenset[str] = frozenset()
    coverage_gaps: frozenset[str] = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "alternatives", tuple(self.alternatives))
        object.__setattr__(self, "equivalent_candidate_ids", frozenset(self.equivalent_candidate_ids))
        object.__setattr__(self, "coverage_gaps", frozenset(self.coverage_gaps))
        if not self.label or not (self.alternatives or self.coverage_gaps) or not isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Forecast demand needs a label, alternatives or a coverage gap, and positive weight")
        if not self.equivalent_candidate_ids <= {alt.candidate_id for alt in self.alternatives}:
            raise ValueError("GPU equivalence must refer to a declared probe alternative")


@dataclass(frozen=True, slots=True)
class FragmentationObservation:
    score: float | None
    available: tuple[str, ...]
    blocked: tuple[str, ...]
    unknown: tuple[str, ...]
    total_weight: float
    known_weight: float


class FragmentationEstimator:
    def __init__(self, pool=(), *, optimizer=None):
        self.pool = tuple(pool)
        if len({d.label for d in self.pool}) != len(self.pool):
            raise ValueError("Forecast demand labels must be unique")
        self.optimizer = optimizer if optimizer is not None else JointPlacementOptimizer()

    def observe(self, snapshot: ResourceSnapshot) -> FragmentationObservation:
        available, blocked, unknown = [], [], []
        known_weight = blocked_weight = 0.0
        for demand in self.pool:
            states = [self.optimizer.evaluate(option.allocation, snapshot).status for option in demand.alternatives]
            if FeasibilityStatus.PASS in states:
                available.append(demand.label)
                known_weight += demand.weight
            elif FeasibilityStatus.UNKNOWN in states or demand.coverage_gaps or demand.equivalent_candidate_ids:
                unknown.append(demand.label)
            else:
                blocked.append(demand.label)
                known_weight += demand.weight
                blocked_weight += demand.weight
        return FragmentationObservation(
            blocked_weight / known_weight if known_weight else None, tuple(available), tuple(blocked),
            tuple(unknown), sum(demand.weight for demand in self.pool), known_weight,
        )

    def marginal_loss(self, candidate: GeneratedCandidate, snapshot: ResourceSnapshot,
                      before: FragmentationObservation) -> float:
        if not before.available:
            return 0.0
        # A private H2.1 branch of the snapshot, with the same atomic reservation checks.
        trial = NodeResourceLedger(snapshot)
        trial.reserve(candidate.allocation, snapshot.generation)
        after = self.observe(trial.snapshot())
        lost = set(before.available) & set(after.blocked)
        return sum(demand.weight for demand in self.pool if demand.label in lost) / before.known_weight


def residual_resources(snapshot: ResourceSnapshot) -> dict:
    """Report per-SKU slots, parent/NUMA CPU and RAM, and link pools."""
    usage = snapshot.usage()
    capacities = snapshot.capacity_limits()
    nodes = {}
    for node in sorted(snapshot.nodes, key=lambda value: value.node_id):
        free_slots = {}
        for gpu in node.gpus:
            sku = gpu.sku or "UNKNOWN"
            free_slots[sku] = free_slots.get(sku, 0) + int(snapshot.gpu_owner(gpu.gpu_id) is None)
        host = {}
        for key, cap in capacities.items():
            if key.node_id == node.node_id and key.kind in (ResourceKind.CPU, ResourceKind.HOST_RAM):
                host[str(key)] = None if cap is None else cap - usage.get(key, 0)
        nodes[node.node_id] = {"free_gpu_slots_by_sku": free_slots, "free_host_capacity": host}
    links = {key.domain_id: None if cap is None else cap - usage.get(key, 0)
             for key, cap in capacities.items() if key.kind == ResourceKind.BANDWIDTH}
    return {"nodes": nodes, "free_link_bytes_per_second": links}
