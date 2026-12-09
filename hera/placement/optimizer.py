"""Enumerate physical gangs without allocating any resources."""

from dataclasses import dataclass
from itertools import combinations

from hera.models import (
    AllocationCandidate, ExecutionPlan, LinkKind, NodePlacement, OffloadTarget,
    PlacedNode, RankPlacement, Unit,
)
from hera.models.workload import positive_int
from hera.resources import (
    ConstraintCheck, FeasibilityResult, FeasibilityStatus, ResourceSnapshot,
    check_candidate_feasibility,
)


@dataclass(frozen=True, slots=True)
class LinkRoute:
    """An explicit set of approved sharing domains for these placed nodes."""

    node_ids: tuple[str, ...]
    link_ids: tuple[str, ...]

    def __post_init__(self):
        for name in ("node_ids", "link_ids"):
            values = tuple(sorted(getattr(self, name)))
            if len(values) != len(set(values)) or not all(values):
                raise ValueError(f"Route {name} must contain unique nonempty IDs")
            object.__setattr__(self, name, values)
        if not self.node_ids or not self.link_ids:
            raise ValueError("A route requires nodes and at least one sharing domain")


@dataclass(frozen=True, slots=True)
class PlacementIntent:
    coordinator_role: str | None = None
    local_numa_required: bool = False
    routes: tuple[LinkRoute, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "routes", tuple(sorted(set(self.routes), key=lambda r: (r.node_ids, r.link_ids))))


@dataclass(frozen=True, slots=True)
class PlacementSearch:
    placements: tuple[NodePlacement, ...]
    explored_branches: int
    budget_reached: bool


class JointPlacementOptimizer:
    def propose(
        self, plan: ExecutionPlan, snapshot: ResourceSnapshot, intent: PlacementIntent,
        *, limit: int, search_budget: int,
    ) -> PlacementSearch:
        positive_int(limit, "placement limit")
        positive_int(search_budget, "placement search budget")
        if len(plan.gpu.skus) != 1:
            return PlacementSearch((), 0, False)
        groups = {group.role: group for group in plan.gpu.groups}
        coordinator_role = intent.coordinator_role or min(groups)
        if coordinator_role not in groups:
            raise ValueError("Coordinator must name a GPU node role")
        occupied = {device.gpu_id for node in snapshot.nodes for device in node.gpus
                    if snapshot.gpu_owner(device.gpu_id) is not None}
        choices = {}
        for role, group in groups.items():
            eligible = []
            for node in snapshot.nodes:
                cards = tuple(sorted(
                    (dev for dev in node.gpus if dev.sku == group.sku and dev.gpu_id not in occupied),
                    key=lambda dev: dev.gpu_id,
                ))
                if len(cards) >= group.count:
                    eligible.append((node, cards))
            choices[role] = sorted(eligible, key=lambda item: (len(item[1]) - group.count, item[0].node_id))
        ordered = sorted(groups, key=lambda role: (len(choices[role]), -groups[role].count, role))
        if any(not choices[role] for role in ordered):
            return PlacementSearch((), 0, False)

        placed = {}
        result = []
        visited = 0
        limited = False

        def visit(depth, used_nodes):
            nonlocal visited, limited
            if depth == len(ordered):
                for placement in self._materialize(plan, snapshot, intent, coordinator_role, placed):
                    if len(result) == limit:
                        limited = True
                        return
                    result.append(placement)
                return
            role = ordered[depth]
            for node, cards in choices[role]:
                if node.node_id in used_nodes:
                    continue
                for selected in combinations(cards, groups[role].count):
                    if visited == search_budget or len(result) == limit:
                        limited = True
                        return
                    visited += 1
                    placed[role] = (node, selected)
                    visit(depth + 1, used_nodes | {node.node_id})
                    del placed[role]
                    if limited:
                        return

        visit(0, set())
        return PlacementSearch(tuple(result), visited, limited)

    @staticmethod
    def _materialize(plan, snapshot, intent, coordinator_role, placed):
        rank = 0
        nodes = []
        pcie = set()
        for role in sorted(placed):
            node, devices = placed[role]
            mapped = []
            for device in devices:
                numa = device.numa_id if intent.local_numa_required or node.numa_domains else None
                mapped.append(RankPlacement(rank, device.gpu_id, numa, intent.local_numa_required))
                rank += 1
                requires_pcie = plan.offload_target == OffloadTarget.HOST or LinkKind.PCIE in plan.required_link_kinds
                if requires_pcie and device.pcie_link_id is not None:
                    pcie.add(device.pcie_link_id)
            nodes.append(PlacedNode(role, node.node_id, tuple(mapped)))
        node_ids = tuple(sorted(node.node_id for node in nodes))
        routes = {tuple(sorted(pcie | set(route.link_ids))) for route in intent.routes if route.node_ids == node_ids}
        for links in sorted(routes or {tuple(sorted(pcie))}):
            yield NodePlacement(
                tuple(nodes), placed[coordinator_role][0].node_id, links,
                snapshot.topology_revision, plan.source,
            )

    @staticmethod
    def gpu_visible(candidate: AllocationCandidate, snapshot: ResourceSnapshot) -> bool:
        """GPU-only view. This method does not read CPU, RAM or link amounts."""
        cards = {(node.node_id, device.gpu_id): device.sku
                 for node in snapshot.nodes for device in node.gpus}
        expected = {group.role: group.sku for group in candidate.plan.gpu.groups}
        targets = [(node, rank) for node in candidate.placement.nodes for rank in node.ranks]
        return len(candidate.plan.gpu.skus) == 1 and all(
            cards.get((node.node_id, rank.gpu_id)) is not None
            and cards[node.node_id, rank.gpu_id] == expected.get(node.role)
            and snapshot.gpu_owner(rank.gpu_id) is None
            for node, rank in targets
        ) and len({rank.gpu_id for _, rank in targets}) == candidate.plan.gpu.count == len(targets)

    @staticmethod
    def evaluate(candidate: AllocationCandidate, snapshot: ResourceSnapshot) -> FeasibilityResult:
        report = check_candidate_feasibility(candidate, snapshot)
        required = {node.node_id for node in candidate.placement.nodes}
        if len(required) < 2:
            return report
        bound_links = {item.link_id for item in candidate.requirements.bandwidth or ()
                       if item.kind == LinkKind.NETWORK and (item.rate.demand(Unit.BYTES_PER_SECOND) or 0) > 0}
        selected = bound_links & set(candidate.placement.link_ids)
        maps = getattr(snapshot, "resource_maps", None)
        links = (maps[2][key] for key in selected if key in maps[2]) if maps is not None else snapshot.links
        domains = [set(link.node_ids) for link in links
                   if link.link_id in selected and link.kind == LinkKind.NETWORK]
        connected = {min(required)}
        while True:
            extended = connected.union(*(domain for domain in domains if domain & connected))
            if extended == connected:
                break
            connected = extended
        if required <= connected:
            return report
        check = ConstraintCheck(
            FeasibilityStatus.UNKNOWN, "GANG_NETWORK_UNVERIFIED", candidate.placement.placement_id,
            "No bound network sharing path connects every placed node",
        )
        status = FeasibilityStatus.FAIL if report.status == FeasibilityStatus.FAIL else FeasibilityStatus.UNKNOWN
        return FeasibilityResult(status, (*report.checks, check), ())
