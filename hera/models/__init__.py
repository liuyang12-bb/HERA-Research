"""Public objects shared by profile and admission code."""

from .candidate import (
    AllocationCandidate, BandwidthRequirement, CPURequirement, HostMemoryRequirement,
    NodePlacement, ParentCPURequirement, PerformancePrediction, PlacedNode, RankPlacement,
    RequirementBinding, ResourceRequirements, ResourceScope, ScopeKind, VRAMRequirement,
)
from .evidence import EvidenceSource, EvidenceStatus, ResourceEvidence, Unit
from .workload import (
    BatchSemantics, ExecutionPlan, GPUConfiguration, GPUGroup, Job, LinkKind, OffloadTarget, Parallelism,
    WorkloadFingerprint,
)
