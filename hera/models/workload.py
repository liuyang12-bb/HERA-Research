"""Immutable workload and execution identities for the uniform-plan prototype."""

from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
import json
import re

from .evidence import EvidenceSource


class LinkKind(StrEnum):
    HOST_MEMORY = "HOST_MEMORY"
    PCIE = "PCIE"
    GPU_FABRIC = "GPU_FABRIC"
    NETWORK = "NETWORK"


class OffloadTarget(StrEnum):
    NONE = "NONE"
    HOST = "HOST"


def identity(kind: str, version: int, *fields) -> str:
    payload = json.dumps([kind, version, *fields], ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + sha256(payload.encode("utf-8")).hexdigest()


def _digest(value: str) -> bool:
    return re.fullmatch(r"sha256:[a-f0-9]{64}", value) is not None


def positive_int(value, field_name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class WorkloadFingerprint:
    model_revision: str
    graph_digest: str
    input_signature: str
    dtype: str
    optimizer_signature: str
    training_semantics_version: str
    source: EvidenceSource
    version: int = 1
    key: str = field(init=False)

    def __post_init__(self):
        fields = (self.model_revision, self.graph_digest, self.input_signature, self.dtype,
                  self.optimizer_signature, self.training_semantics_version)
        if not all(fields) or not _digest(self.graph_digest):
            raise ValueError("A workload needs a graph digest and complete training identity")
        object.__setattr__(self, "key", identity("workload", self.version, *fields))


@dataclass(frozen=True, slots=True)
class Job:
    job_id: str
    workload: WorkloadFingerprint
    remaining_optimizer_steps: int
    source: EvidenceSource
    version: int = 1

    def __post_init__(self):
        if not self.job_id or type(self.remaining_optimizer_steps) is not int or self.remaining_optimizer_steps < 0:
            raise ValueError("Job requires an owner and nonnegative optimizer steps")


@dataclass(frozen=True, slots=True)
class BatchSemantics:
    global_samples: int
    microbatch_samples: int | None
    accumulation_steps: int | None
    version: int = 1

    def __post_init__(self):
        positive_int(self.global_samples, "global_samples")
        if (self.microbatch_samples is None) != (self.accumulation_steps is None):
            raise ValueError("Microbatch and accumulation must both be known or both be opaque")
        if self.microbatch_samples is not None:
            positive_int(self.microbatch_samples, "microbatch_samples")
            positive_int(self.accumulation_steps, "accumulation_steps")


@dataclass(frozen=True, slots=True)
class Parallelism:
    pp: int
    dp: int
    tp: int
    version: int = 1

    def __post_init__(self):
        for axis in ("pp", "dp", "tp"):
            positive_int(getattr(self, axis), axis)

    @property
    def gpu_count(self) -> int:
        return self.pp * self.dp * self.tp


@dataclass(frozen=True, slots=True)
class GPUGroup:
    """The GPUs of one SKU assigned to an abstract node role."""

    role: str
    sku: str
    count: int
    version: int = 1

    def __post_init__(self):
        if not self.role or not self.sku:
            raise ValueError("A GPU group requires a role and SKU")
        positive_int(self.count, "gpu count")


@dataclass(frozen=True, slots=True)
class GPUConfiguration:
    groups: tuple[GPUGroup, ...]
    topology_class: str
    version: int = 1
    configuration_id: str = field(init=False)

    def __post_init__(self):
        groups = tuple(sorted(self.groups, key=lambda g: (g.role, g.sku)))
        if not groups or not self.topology_class:
            raise ValueError("GPU configuration requires groups and a topology class")
        if len({(g.role, g.sku) for g in groups}) != len(groups):
            raise ValueError("Repeated GPU role and SKU group")
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "configuration_id", identity(
            "gpu", self.version, self.topology_class,
            [(g.version, g.role, g.sku, g.count) for g in groups],
        ))

    @property
    def count(self) -> int:
        return sum(group.count for group in self.groups)

    @property
    def skus(self) -> frozenset[str]:
        return frozenset(group.sku for group in self.groups)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    workload: WorkloadFingerprint
    gpu: GPUConfiguration
    batch: BatchSemantics
    parallelism: Parallelism | None
    backend: str
    backend_version: str
    partition_digest: str
    runtime_options_digest: str
    strategy: str
    source: EvidenceSource
    zero_stage: int | None = 0
    offload_target: OffloadTarget | None = OffloadTarget.NONE
    activation_checkpointing: bool | None = False
    required_link_kinds: tuple[LinkKind, ...] = ()
    version: int = 1
    plan_id: str = field(init=False)

    def __post_init__(self):
        if not self.backend or not self.backend_version or not self.strategy:
            raise ValueError("An execution plan requires a backend, version and strategy")
        if not _digest(self.partition_digest) or not _digest(self.runtime_options_digest):
            raise ValueError("Plan identity requires partition/mesh and runtime-option digests")
        opaque = self.backend == "arena-opaque-profile"
        if self.parallelism is not None and self.gpu.count != self.parallelism.gpu_count:
            raise ValueError("GPU count does not match uniform PP × DP × TP")
        if not opaque and (self.parallelism is None or self.batch.microbatch_samples is None):
            raise ValueError("Only an opaque Arena profile may omit the parallelism or microbatch")
        if self.zero_stage is not None or not opaque:
            if type(self.zero_stage) is not int or not 0 <= self.zero_stage <= 3:
                raise ValueError("ZeRO stage must be an integer from zero to three")
        if not isinstance(self.offload_target, OffloadTarget) and not (opaque and self.offload_target is None):
            raise ValueError("Plan needs a valid offload target")
        if type(self.activation_checkpointing) is not bool and not (opaque and self.activation_checkpointing is None):
            raise ValueError("Plan needs an activation checkpointing flag")
        if not all(isinstance(kind, LinkKind) for kind in self.required_link_kinds):
            raise ValueError("Plan names an unrecognized link kind")
        link_kinds = tuple(sorted(set(self.required_link_kinds)))
        object.__setattr__(self, "required_link_kinds", link_kinds)
        batch = self.batch
        pipe = self.parallelism
        if pipe is not None and batch.microbatch_samples is not None:
            if batch.global_samples != batch.microbatch_samples * batch.accumulation_steps * pipe.dp:
                raise ValueError("Batch does not match uniform microbatch × accumulation × DP")
        object.__setattr__(self, "plan_id", identity(
            "plan", self.version, self.workload.key, self.gpu.configuration_id, self.backend,
            self.backend_version, self.partition_digest, self.runtime_options_digest, self.strategy,
            self.zero_stage, self.offload_target, self.activation_checkpointing, link_kinds,
            [batch.version, batch.global_samples, batch.microbatch_samples, batch.accumulation_steps],
            None if pipe is None else [pipe.version, pipe.pp, pipe.dp, pipe.tp],
        ))
