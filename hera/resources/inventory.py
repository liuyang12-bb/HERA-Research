"""Immutable inventory and leases for one scheduling process."""

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from hera.models import EvidenceSource, LinkKind, ResourceEvidence, Unit


class ResourceKind(StrEnum):
    GPU_SLOT = "GPU_SLOT"
    VRAM = "VRAM"
    CPU = "CPU"
    PARENT_CPU_BUDGET = "PARENT_CPU_BUDGET"
    HOST_RAM = "HOST_RAM"
    BANDWIDTH = "BANDWIDTH"


_RESOURCE_UNITS = {
    ResourceKind.VRAM: Unit.VRAM_BYTES,
    ResourceKind.CPU: Unit.MILLICORES,
    ResourceKind.HOST_RAM: Unit.RAM_BYTES,
    ResourceKind.BANDWIDTH: Unit.BYTES_PER_SECOND,
}


@dataclass(frozen=True, slots=True)
class ResourceKey:
    kind: ResourceKind
    node_id: str | None = None
    domain_id: str | None = None

    def __str__(self):
        return "/".join(part for part in (self.kind, self.node_id, self.domain_id) if part is not None)


@dataclass(frozen=True, slots=True)
class ResourceClaim:
    key: ResourceKey
    amount: int

    def __post_init__(self):
        if type(self.amount) is not int or self.amount < 0:
            raise ValueError("Claims must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class GPUDevice:
    gpu_id: str
    sku: str | None
    vram_capacity: ResourceEvidence
    numa_id: str | None = None
    pcie_link_id: str | None = None
    version: int = 1


@dataclass(frozen=True, slots=True)
class NUMADomain:
    numa_id: str
    cpu_capacity: ResourceEvidence
    ram_capacity: ResourceEvidence
    version: int = 1


@dataclass(frozen=True, slots=True)
class BandwidthDomain:
    """A shared pool with an explicitly managed bytes/s reservation capacity."""

    link_id: str
    kind: LinkKind
    capacity: ResourceEvidence
    node_ids: tuple[str, ...]
    version: int = 1

    def __post_init__(self):
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        if not self.link_id or not self.node_ids:
            raise ValueError("A bandwidth pool requires an ID and participating nodes")


@dataclass(frozen=True, slots=True)
class ParentCPUBudget:
    domain_id: str
    capacity: ResourceEvidence

    def __post_init__(self):
        if not self.domain_id or self.capacity.unit != Unit.PARENT_CPU_BUDGET_BASIS_POINTS:
            raise ValueError("A parent CPU budget needs a named domain and its own basis-point unit")
        if self.capacity.value is not None and not 0 < self.capacity.value <= 10000:
            raise ValueError("A known parent CPU budget must be within 1–10000 basis points")


@dataclass(frozen=True, slots=True)
class NodeResources:
    node_id: str
    gpus: tuple[GPUDevice, ...]
    cpu_capacity: ResourceEvidence
    ram_capacity: ResourceEvidence
    numa_domains: tuple[NUMADomain, ...] | None
    source: EvidenceSource
    logical_cpus: ResourceEvidence | None = None
    version: int = 1
    parent_cpu_budget: ParentCPUBudget | None = None

    def __post_init__(self):
        object.__setattr__(self, "gpus", tuple(self.gpus))
        if self.numa_domains is not None:
            object.__setattr__(self, "numa_domains", tuple(self.numa_domains))
        if not self.node_id:
            raise ValueError("A node requires an identifier")
        if self.numa_domains and len({x.numa_id for x in self.numa_domains}) != len(self.numa_domains):
            raise ValueError(f"Duplicate NUMA domain on node {self.node_id}")


class LeaseState(StrEnum):
    RESERVED = "RESERVED"
    COMMITTED = "COMMITTED"
    ROLLED_BACK = "ROLLED_BACK"
    RELEASED = "RELEASED"

    @property
    def active(self):
        return self in (LeaseState.RESERVED, LeaseState.COMMITTED)


@dataclass(frozen=True, slots=True)
class AllocationLease:
    lease_id: str
    owner_id: str
    plan_id: str
    placement_id: str
    resource_revision: str
    source: EvidenceSource
    reserved_generation: int
    updated_generation: int
    state: LeaseState
    claims: tuple[ResourceClaim, ...]
    version: int = 1

    def __post_init__(self):
        object.__setattr__(self, "claims", tuple(self.claims))


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    generation: int
    topology_revision: str
    nodes: tuple[NodeResources, ...]
    links: tuple[BandwidthDomain, ...]
    allocations: tuple[AllocationLease, ...] = ()
    version: int = 1

    def __post_init__(self):
        for attr in ("nodes", "links", "allocations"):
            object.__setattr__(self, attr, tuple(getattr(self, attr)))
        if type(self.generation) is not int or self.generation < 0 or not self.topology_revision:
            raise ValueError("Inventory requires a nonnegative generation and topology revision")
        node_ids = {node.node_id for node in self.nodes}
        if len(node_ids) != len(self.nodes):
            raise ValueError("Duplicate node identifier")
        pools = [node.parent_cpu_budget.domain_id for node in self.nodes if node.parent_cpu_budget]
        if len(set(pools)) != len(pools):
            raise ValueError("A parent CPU budget domain must belong to exactly one node")
        gpu_ids = [device.gpu_id for node in self.nodes for device in node.gpus]
        if not all(gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
            raise ValueError("Physical GPU IDs must be globally unique and nonempty")
        if len({link.link_id for link in self.links}) != len(self.links):
            raise ValueError("Duplicate bandwidth domain")
        if any(set(link.node_ids) - node_ids for link in self.links):
            raise ValueError("Bandwidth domain references an absent node")

    def capacity_limits(self) -> dict[ResourceKey, int | None]:
        limits = {}
        for node in self.nodes:
            for device in node.gpus:
                limits[ResourceKey(ResourceKind.GPU_SLOT, node.node_id, device.gpu_id)] = 1
                limits[ResourceKey(ResourceKind.VRAM, node.node_id, device.gpu_id)] = (
                    device.vram_capacity.supply(Unit.VRAM_BYTES)
                )
            for kind, capacity in ((ResourceKind.CPU, node.cpu_capacity),
                                   (ResourceKind.HOST_RAM, node.ram_capacity)):
                limits[ResourceKey(kind, node.node_id)] = capacity.supply(_RESOURCE_UNITS[kind])
            if pool := node.parent_cpu_budget:
                limits[ResourceKey(ResourceKind.PARENT_CPU_BUDGET, node.node_id, pool.domain_id)] = (
                    pool.capacity.supply(Unit.PARENT_CPU_BUDGET_BASIS_POINTS)
                )
            for domain in node.numa_domains or ():
                for kind, capacity in ((ResourceKind.CPU, domain.cpu_capacity),
                                       (ResourceKind.HOST_RAM, domain.ram_capacity)):
                    limits[ResourceKey(kind, node.node_id, domain.numa_id)] = capacity.supply(
                        _RESOURCE_UNITS[kind]
                    )
        for link in self.links:
            limits[ResourceKey(ResourceKind.BANDWIDTH, domain_id=link.link_id)] = (
                link.capacity.supply(Unit.BYTES_PER_SECOND)
            )
        return limits

    def usage(self) -> dict[ResourceKey, int]:
        """Return held plus committed quantities without truncating or subtracting."""
        occupied = defaultdict(int)
        for lease in self.allocations:
            if lease.state.active:
                for claim in lease.claims:
                    occupied[claim.key] += claim.amount
        return dict(occupied)

    def gpu_owner(self, gpu_id: str) -> str | None:
        for lease in self.allocations:
            if lease.state.active and any(
                claim.key.kind == ResourceKind.GPU_SLOT and claim.key.domain_id == gpu_id
                for claim in lease.claims
            ):
                return lease.owner_id
        return None
