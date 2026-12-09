"""Resolve a candidate to physical resource domains and check one immutable snapshot."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum

from hera.models import AllocationCandidate, LinkKind, OffloadTarget, ScopeKind, Unit

from .inventory import LeaseState, ResourceClaim, ResourceKey, ResourceKind, ResourceSnapshot


class FeasibilityStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class ConstraintCheck:
    status: FeasibilityStatus
    code: str
    subject: str
    reason: str
    requested: int | None = None
    available: int | None = None


@dataclass(frozen=True, slots=True)
class FeasibilityResult:
    status: FeasibilityStatus
    checks: tuple[ConstraintCheck, ...]
    claims: tuple[ResourceClaim, ...]


class _Assessment:
    def __init__(self, candidate, snapshot):
        self.candidate = candidate
        self.snapshot = snapshot
        maps = getattr(snapshot, "resource_maps", None)
        if maps is None:
            maps = ({node.node_id: node for node in snapshot.nodes},
                    {gpu.gpu_id: (node.node_id, gpu) for node in snapshot.nodes for gpu in node.gpus},
                    {link.link_id: link for link in snapshot.links})
        self.nodes, self.devices, self.links = maps
        self.placed_nodes = set()
        self.placed_ranks = {}
        self.placed_gpus = {}
        self.used_offload_links = set()
        self.checks = []
        self.amounts = defaultdict(int)

    def fail(self, code, subject, reason):
        self.checks.append(ConstraintCheck(FeasibilityStatus.FAIL, code, str(subject), reason))

    def unknown(self, code, subject, reason):
        self.checks.append(ConstraintCheck(FeasibilityStatus.UNKNOWN, code, str(subject), reason))

    def check_identity(self):
        candidate = self.candidate
        plan, placement = candidate.plan, candidate.placement
        binding = candidate.requirements.binding
        if candidate.job.workload.key != plan.workload.key:
            self.fail("WORKLOAD_MISMATCH", candidate.job.job_id, "Job and plan describe different workloads")
        if (binding.plan_id, binding.placement_id) != (plan.plan_id, placement.placement_id):
            self.fail("BINDING_MISMATCH", plan.plan_id, "Requirements are bound to a different plan or placement")
        if not binding.resource_revision:
            self.unknown("RESOURCE_REVISION_MISSING", plan.plan_id, "Requirement revision is missing")
        if placement.topology_revision != self.snapshot.topology_revision:
            self.fail("TOPOLOGY_MISMATCH", placement.placement_id, "Placement is for a different topology revision")
        if len(plan.gpu.skus) != 1:
            self.fail("MIXED_SKU_UNSUPPORTED", plan.plan_id, "H2.1 admits only one GPU SKU per job")
        indexed = getattr(self.snapshot, "leases_for", None)
        leases = indexed(candidate.job.job_id) if indexed else self.snapshot.allocations
        for lease in leases:
            if lease.owner_id != candidate.job.job_id:
                continue
            if lease.state.active:
                self.fail("OWNER_ALREADY_ALLOCATED", candidate.job.job_id, "Owner already has an active lease")
            elif lease.state == LeaseState.RELEASED:
                self.fail("OWNER_ALREADY_RELEASED", candidate.job.job_id, "Owner IDs cannot be reused after release")

    def resolve_placement(self):
        plan, placement = self.candidate.plan, self.candidate.placement
        requested_by_role = Counter()
        for group in plan.gpu.groups:
            requested_by_role[group.role] += group.count
        requested_ranks = {r for r in range(plan.gpu.count)}
        actual_by_role = Counter()
        roles = set()
        for node in placement.nodes:
            if node.node_id in self.placed_nodes or node.role in roles:
                self.fail("DUPLICATE_NODE_ROLE", node.node_id, "Each physical node and role must be unique")
            self.placed_nodes.add(node.node_id)
            roles.add(node.role)
            if node.node_id not in self.nodes:
                self.fail("NODE_NOT_IN_INVENTORY", node.node_id, "Placement node is absent from the snapshot")
            if node.ranks:
                actual_by_role[node.role] += len(node.ranks)
            for rank in node.ranks:
                self.resolve_rank(node, rank, plan)
        if requested_by_role != actual_by_role or set(self.placed_ranks) != requested_ranks:
            self.fail("GPU_SHAPE_MISMATCH", plan.plan_id, "Placement rank counts or node roles differ from the plan")
        if placement.coordinator_node_id not in self.placed_nodes:
            self.fail("COORDINATOR_NOT_PLACED", placement.coordinator_node_id, "Job scope needs a placed coordinator")

    def resolve_rank(self, node, rank, plan):
        if type(rank.rank) is not int or rank.rank < 0 or rank.rank in self.placed_ranks:
            self.fail("DUPLICATE_OR_INVALID_RANK", rank.rank, "A rank must be a unique nonnegative integer")
        else:
            self.placed_ranks[rank.rank] = (node.node_id, rank.numa_id)
        if rank.gpu_id in self.placed_gpus:
            self.fail("DUPLICATE_GPU_ID", rank.gpu_id, "The same physical GPU was requested again")
            return
        self.placed_gpus[rank.gpu_id] = (node.node_id, rank.numa_id)
        device = self.devices.get(rank.gpu_id)
        if device is None or device[0] != node.node_id:
            self.fail("GPU_NOT_ON_NODE", rank.gpu_id, f"GPU is not in inventory on {node.node_id}")
            return
        gpu = device[1]
        expected_skus = {group.sku for group in plan.gpu.groups if group.role == node.role}
        if gpu.sku is None:
            self.unknown("GPU_SKU_UNKNOWN", gpu.gpu_id, "Inventory does not identify the GPU SKU")
        elif gpu.sku not in expected_skus:
            self.fail("GPU_SKU_MISMATCH", gpu.gpu_id, f"Inventory SKU {gpu.sku} is not in the node role")
        if rank.local_numa_required:
            if rank.numa_id is None or gpu.numa_id is None:
                self.unknown("GPU_NUMA_UNKNOWN", gpu.gpu_id, "Local NUMA placement has no verified mapping")
            elif rank.numa_id != gpu.numa_id:
                self.fail("GPU_NUMA_MISMATCH", gpu.gpu_id, "Required local NUMA mapping differs from the GPU")
        if rank.numa_id is not None:
            node_inventory = self.nodes[node.node_id]
            if node_inventory.numa_domains is None:
                self.unknown("NUMA_INVENTORY_UNKNOWN", node.node_id, "Rank references an unverified NUMA inventory")
            elif not any(d.numa_id == rank.numa_id for d in node_inventory.numa_domains):
                self.fail("NUMA_DOMAIN_ABSENT", rank.numa_id, f"Rank domain is absent on {node.node_id}")
        if plan.offload_target == OffloadTarget.HOST:
            if gpu.pcie_link_id is None:
                self.unknown("OFFLOAD_PCIE_UNKNOWN", gpu.gpu_id, "Host offload needs the GPU's PCIe sharing domain")
            else:
                self.used_offload_links.add(gpu.pcie_link_id)
        self.amounts[ResourceKey(ResourceKind.GPU_SLOT, node.node_id, rank.gpu_id)] = 1

    def resolve_scope(self, scope, label):
        if scope.kind == ScopeKind.RANK:
            target = self.placed_ranks.get(scope.target)
        elif scope.kind == ScopeKind.GPU:
            target = self.placed_gpus.get(scope.target)
        elif scope.kind == ScopeKind.JOB:
            target = ((self.candidate.placement.coordinator_node_id, None)
                      if scope.target == self.candidate.job.job_id else None)
        else:
            target = (scope.target, None) if scope.target in self.placed_nodes else None
        if target is None or target[0] not in self.placed_nodes or target[0] not in self.nodes:
            self.fail("SCOPE_NOT_PLACED", label, "Requirement scope has no matching placed resource")
            return None
        node_id, mapped_numa = target
        if scope.numa_id is not None and mapped_numa is not None and scope.numa_id != mapped_numa:
            self.fail("NUMA_SCOPE_MISMATCH", label, "Requirement and rank select different NUMA domains")
            return None
        return node_id, scope.numa_id if scope.numa_id is not None else mapped_numa

    def check_host(self, requirements, kind, unit, attr):
        covered = set()
        for requirement in requirements:
            label = requirement.requirement_id
            target = self.resolve_scope(requirement.scope, label)
            if target is None:
                continue
            node_id, numa_id = target
            covered.add(node_id)
            metric = getattr(requirement, attr)
            amount = metric.demand(unit)
            if amount is None:
                self.unknown("DEMAND_UNCERTIFIED", label, f"Need a certified {unit} upper bound ({metric.status}, {metric.unit})")
                continue
            self.amounts[ResourceKey(kind, node_id)] += amount
            node = self.nodes[node_id]
            if numa_id is not None:
                if node.numa_domains is None:
                    self.unknown("NUMA_INVENTORY_UNKNOWN", label, "Named NUMA domain has no inventory")
                elif not any(domain.numa_id == numa_id for domain in node.numa_domains):
                    self.fail("NUMA_DOMAIN_ABSENT", label, f"Domain {numa_id} is absent on {node_id}")
                else:
                    self.amounts[ResourceKey(kind, node_id, numa_id)] += amount
            elif amount and node.numa_domains != ():
                self.unknown("NUMA_BINDING_UNKNOWN", label, f"Positive {kind} requires a known NUMA pool on {node_id}")
        for node_id in sorted(self.placed_nodes - covered):
            self.unknown("HOST_DEMAND_MISSING", f"{kind}/{node_id}", "Placed node lacks a bound resource requirement")

    def check_parent_cpu_budget(self, requirement):
        node_id = self.candidate.placement.coordinator_node_id
        enabled = any(self.nodes[node].parent_cpu_budget for node in self.placed_nodes if node in self.nodes)
        if not enabled and requirement is None:
            return
        if self.placed_nodes != {node_id} or self.candidate.plan.gpu.count != 1:
            self.fail("PARENT_CPU_BUDGET_SHAPE", node_id, "Parent CPU reservations support one node and one GPU")
            return
        if requirement is None:
            self.unknown("PARENT_CPU_BUDGET_DEMAND_MISSING", node_id, "An enabled pool requires a job reservation")
            return
        node = self.nodes.get(node_id)
        pool = node.parent_cpu_budget if node else None
        if requirement.node_id != node_id or (requirement.domain_id is not None and
                                              (pool is None or requirement.domain_id != pool.domain_id)):
            self.fail("PARENT_CPU_BUDGET_DOMAIN", node_id, "The claim does not bind to the placed parent domain")
            return
        if pool is None:
            self.unknown("PARENT_CPU_BUDGET_CAPACITY_MISSING", node_id, "No parent CPU budget at this placement")
            return
        if requirement.domain_id is None:
            self.unknown("PARENT_CPU_BUDGET_DOMAIN_MISSING", node_id, "The claim has no parent domain binding")
            return
        unit = Unit.PARENT_CPU_BUDGET_BASIS_POINTS
        if requirement.reserved.unit != unit:
            self.fail("PARENT_CPU_BUDGET_UNIT", node_id, f"Parent CPU reservations require {unit}")
            return
        amount = requirement.reserved.demand(unit)
        if amount is None:
            self.unknown("PARENT_CPU_BUDGET_DEMAND_UNCERTIFIED", node_id, "Missing a scoped upper bound")
        elif not 0 < amount <= 10000:
            self.fail("PARENT_CPU_BUDGET_AMOUNT", node_id, "A reservation must be within 1–10000 basis points")
        else:
            self.amounts[ResourceKey(ResourceKind.PARENT_CPU_BUDGET, node_id, pool.domain_id)] = amount

    def check_vram(self):
        covered = set()
        for requirement in self.candidate.requirements.vram:
            gpu_id = requirement.gpu_id
            if gpu_id in covered:
                self.fail("DUPLICATE_VRAM_BOUND", gpu_id, "One physical GPU needs one aggregate VRAM bound")
                continue
            covered.add(gpu_id)
            if gpu_id not in self.placed_gpus:
                self.fail("SCOPE_NOT_PLACED", gpu_id, "VRAM refers to an unplaced GPU")
                continue
            amount = requirement.peak.demand(Unit.VRAM_BYTES)
            if amount is None:
                self.unknown("VRAM_DEMAND_UNCERTIFIED", gpu_id, "Missing certified GPU VRAM upper bound")
            else:
                self.amounts[ResourceKey(ResourceKind.VRAM, self.placed_gpus[gpu_id][0], gpu_id)] = amount
        for gpu_id in sorted(self.placed_gpus.keys() - covered):
            self.unknown("VRAM_DEMAND_MISSING", gpu_id, "GPU lacks a VRAM requirement")

    def check_links(self):
        requirements = self.candidate.requirements.bandwidth
        selected = set(self.candidate.placement.link_ids)
        if len(selected) != len(self.candidate.placement.link_ids):
            self.fail("DUPLICATE_LINK_ID", "placement", "A placement repeats the same bandwidth domain")
        for link_id in sorted(selected):
            link = self.links.get(link_id)
            if link is None:
                self.unknown("LINK_INVENTORY_UNKNOWN", link_id, "No managed pool for this link")
            elif self.placed_nodes.isdisjoint(link.node_ids):
                self.fail("LINK_NOT_LOCAL_TO_PLACEMENT", link_id, "No placed node participates in this domain")
        if requirements is None:
            self.unknown("BANDWIDTH_REQUIREMENTS_UNKNOWN", "placement", "No bound bandwidth envelope")
            return
        covered = set()
        kinds = set()
        for requirement in requirements:
            link_id = requirement.link_id
            if link_id not in selected:
                self.fail("LINK_NOT_PLACED", link_id, "Requirement is for a link outside the placement")
                continue
            covered.add(link_id)
            link = self.links.get(link_id)
            if link is not None and link.kind != requirement.kind:
                self.fail("LINK_KIND_MISMATCH", link_id, "Link type does not match the requirement")
                continue
            kinds.add(requirement.kind)
            amount = requirement.rate.demand(Unit.BYTES_PER_SECOND)
            if amount is None:
                self.unknown("BANDWIDTH_DEMAND_UNCERTIFIED", link_id, "Missing certified bytes/s upper bound")
            else:
                self.amounts[ResourceKey(ResourceKind.BANDWIDTH, domain_id=link_id)] += amount
        for link_id in sorted((selected | self.used_offload_links) - covered):
            self.unknown("LINK_DEMAND_MISSING", link_id, "Known placement/offload domain lacks a bound demand")
        required_kinds = set(self.candidate.plan.required_link_kinds)
        if self.candidate.plan.offload_target == OffloadTarget.HOST:
            required_kinds.add(LinkKind.PCIE)
            for link_id in sorted(self.used_offload_links & self.links.keys()):
                if self.links[link_id].kind != LinkKind.PCIE:
                    self.fail("OFFLOAD_PCIE_KIND_MISMATCH", link_id, "The offload root must be a PCIe domain")
        for kind in sorted(required_kinds - kinds):
            self.unknown("LINK_KIND_REQUIRED", kind, "The plan has no bound requirement for this link type")

    def resource_claims(self):
        return tuple(ResourceClaim(key, amount) for key, amount in
                     sorted(self.amounts.items(), key=lambda item: str(item[0])))

    def result(self):
        limits = self.snapshot.capacity_limits()
        usage = self.snapshot.usage()
        claims = self.resource_claims()
        for claim in claims:
            limit = limits.get(claim.key)
            if limit is None:
                self.unknown("CAPACITY_UNCERTIFIED", claim.key, "No certified capacity lower bound in the required unit")
                continue
            free = limit - usage.get(claim.key, 0)
            ok = claim.amount <= free
            self.checks.append(ConstraintCheck(
                FeasibilityStatus.PASS if ok else FeasibilityStatus.FAIL,
                "CAPACITY_OK" if ok else "CAPACITY_EXCEEDED", str(claim.key),
                "Fits the physical resource domain" if ok else "Requested amount exceeds currently available capacity",
                claim.amount, free,
            ))
        statuses = {entry.status for entry in self.checks}
        status = next((value for value in (FeasibilityStatus.FAIL, FeasibilityStatus.UNKNOWN)
                       if value in statuses), FeasibilityStatus.PASS)
        return FeasibilityResult(status, tuple(self.checks), claims if status == FeasibilityStatus.PASS else ())


def resolve_candidate_constraints(candidate: AllocationCandidate, snapshot: ResourceSnapshot):
    """Resolve placement and evidence before comparing claims to current capacities."""
    assessment = _Assessment(candidate, snapshot)
    assessment.check_identity()
    assessment.resolve_placement()
    req = candidate.requirements
    requirement_ids = [r.requirement_id for r in (*req.cpu, *req.host_memory, *req.vram, *(req.bandwidth or ()))]
    if len(set(requirement_ids)) != len(requirement_ids) or not all(requirement_ids):
        assessment.fail("DUPLICATE_OR_EMPTY_REQUIREMENT_ID", candidate.job.job_id, "Resource claim identities must be unique")
    assessment.check_host(req.cpu, ResourceKind.CPU, Unit.MILLICORES, "reserved")
    assessment.check_host(req.host_memory, ResourceKind.HOST_RAM, Unit.RAM_BYTES, "peak")
    assessment.check_parent_cpu_budget(req.parent_cpu_budget)
    assessment.check_vram()
    assessment.check_links()
    return assessment


def check_candidate_feasibility(candidate: AllocationCandidate, snapshot: ResourceSnapshot) -> FeasibilityResult:
    """Check explicit physical mappings and resolve certified demands, without modifying the snapshot."""
    return resolve_candidate_constraints(candidate, snapshot).result()
