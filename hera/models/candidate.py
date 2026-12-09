"""Plan-bound resource requirements and concrete placement."""

from dataclasses import dataclass, field
from enum import StrEnum

from .evidence import EvidenceSource, ResourceEvidence, Unit
from .workload import ExecutionPlan, Job, LinkKind, identity


class ScopeKind(StrEnum):
    JOB = "JOB"
    RANK = "RANK"
    GPU = "GPU"
    NODE = "NODE"



@dataclass(frozen=True, slots=True)
class ResourceScope:
    kind: ScopeKind
    target: str | int
    numa_id: str | None = None
    version: int = 1

    def __post_init__(self):
        if not isinstance(self.kind, ScopeKind):
            raise ValueError("A requirement needs a recognized scope")
        if self.kind == ScopeKind.RANK:
            if type(self.target) is not int or self.target < 0:
                raise ValueError("Rank scope requires a nonnegative rank index")
        elif not isinstance(self.target, str) or not self.target:
            raise ValueError("Job, GPU and node scopes require an identifier")


@dataclass(frozen=True, slots=True)
class CPURequirement:
    requirement_id: str
    scope: ResourceScope
    reserved: ResourceEvidence
    worker_threads: ResourceEvidence | None = None
    cpu_work: ResourceEvidence | None = None
    cpu_rate: ResourceEvidence | None = None
    work_unit: str | None = None
    version: int = 1


@dataclass(frozen=True, slots=True)
class HostMemoryRequirement:
    requirement_id: str
    scope: ResourceScope
    peak: ResourceEvidence
    resident: ResourceEvidence | None = None
    pinned: ResourceEvidence | None = None
    version: int = 1


@dataclass(frozen=True, slots=True)
class VRAMRequirement:
    requirement_id: str
    gpu_id: str
    peak: ResourceEvidence
    version: int = 1


@dataclass(frozen=True, slots=True)
class BandwidthRequirement:
    requirement_id: str
    link_id: str
    kind: LinkKind
    rate: ResourceEvidence
    version: int = 1


@dataclass(frozen=True, slots=True)
class RankPlacement:
    rank: int
    gpu_id: str
    numa_id: str | None = None
    local_numa_required: bool = False
    version: int = 1


@dataclass(frozen=True, slots=True)
class PlacedNode:
    role: str
    node_id: str
    ranks: tuple[RankPlacement, ...]
    version: int = 1

    def __post_init__(self):
        object.__setattr__(self, "ranks", tuple(sorted(self.ranks, key=lambda r: r.rank)))


@dataclass(frozen=True, slots=True)
class NodePlacement:
    nodes: tuple[PlacedNode, ...]
    coordinator_node_id: str
    link_ids: tuple[str, ...]
    topology_revision: str
    source: EvidenceSource
    version: int = 1
    placement_id: str = field(init=False)

    def __post_init__(self):
        nodes = tuple(sorted(self.nodes, key=lambda n: (n.role, n.node_id)))
        link_ids = tuple(sorted(self.link_ids))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "link_ids", link_ids)
        object.__setattr__(self, "placement_id", identity(
            "placement", self.version, self.coordinator_node_id, link_ids, self.topology_revision,
            [[n.version, n.role, n.node_id,
              [[r.version, r.rank, r.gpu_id, r.numa_id, r.local_numa_required] for r in n.ranks]]
             for n in nodes],
        ))


@dataclass(frozen=True, slots=True)
class RequirementBinding:
    plan_id: str
    placement_id: str
    resource_revision: str
    source: EvidenceSource
    version: int = 1


@dataclass(frozen=True, slots=True)
class ParentCPURequirement:
    """One simulation reservation per job in a named node parent budget."""

    node_id: str
    domain_id: str | None
    reserved: ResourceEvidence


@dataclass(frozen=True, slots=True)
class ResourceRequirements:
    binding: RequirementBinding
    cpu: tuple[CPURequirement, ...]
    host_memory: tuple[HostMemoryRequirement, ...]
    vram: tuple[VRAMRequirement, ...]
    bandwidth: tuple[BandwidthRequirement, ...] | None
    version: int = 1
    parent_cpu_budget: ParentCPURequirement | None = None

    def __post_init__(self):
        for name in ("cpu", "host_memory", "vram", "bandwidth"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, tuple(values))


@dataclass(frozen=True, slots=True)
class PerformancePrediction:
    """A profile row may have a source key without a complete HERA plan identity."""

    model_version: str
    iteration_time: ResourceEvidence
    throughput: ResourceEvidence
    plan_id: str | None = None
    placement_id: str | None = None
    version: int = 1

    def __post_init__(self):
        if self.iteration_time.unit != Unit.SECONDS_PER_STEP or self.throughput.unit != Unit.SAMPLES_PER_SECOND:
            raise ValueError("Performance requires seconds/step and samples/s")
        if self.iteration_time.value is not None and self.iteration_time.value <= 0:
            raise ValueError("A known iteration time must be positive")


@dataclass(frozen=True, slots=True)
class AllocationCandidate:
    job: Job
    plan: ExecutionPlan
    placement: NodePlacement
    requirements: ResourceRequirements
    version: int = 1
