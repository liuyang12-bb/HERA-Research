"""Three comparable ordering policies over the same evaluated candidate set."""

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path

from hera.candidates import GeneratedCandidate
from hera.models import Job
from hera.resources import FeasibilityResult, FeasibilityStatus, ResourceKind, ResourceSnapshot

from .fragmentation import FragmentationEstimator


@dataclass(frozen=True, slots=True)
class ScoreWeights:
    cpu: float
    ram: float
    bandwidth: float
    fragmentation: float
    reconfiguration: float

    def __post_init__(self):
        for value in (self.cpu, self.ram, self.bandwidth, self.fragmentation, self.reconfiguration):
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError("Every score weight must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    horizon_seconds: float
    weights: ScoreWeights

    def __post_init__(self):
        if type(self.horizon_seconds) not in (float, int) or not isfinite(self.horizon_seconds) or self.horizon_seconds <= 0:
            raise ValueError("The scoring horizon must be finite and positive")

    @classmethod
    def read(cls, path: str | Path) -> "SchedulerConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if set(data) != {"horizon_seconds", "weights"}:
            raise ValueError("Expected horizon_seconds and weights in policy configuration")
        return cls(data["horizon_seconds"], ScoreWeights(**data["weights"]))


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    option: GeneratedCandidate
    feasibility: FeasibilityResult
    gpu_visible: bool

    @property
    def eligible(self):
        return self.feasibility.status == FeasibilityStatus.PASS and self.option.iteration_seconds is not None


@dataclass(frozen=True, slots=True)
class Score:
    normalized_progress_gain: float
    cpu_shadow_cost: float
    ram_shadow_cost: float
    bandwidth_shadow_cost: float
    fragmentation_cost: float
    reconfiguration_cost: float

    @property
    def total(self):
        return self.normalized_progress_gain - (
            self.cpu_shadow_cost + self.ram_shadow_cost + self.bandwidth_shadow_cost
            + self.fragmentation_cost + self.reconfiguration_cost
        )


@dataclass(frozen=True, slots=True)
class RankedChoice:
    evaluation: CandidateEvaluation
    score: Score | None = None


def _gpu_key(evaluation: CandidateEvaluation):
    option = evaluation.option
    gpu = option.allocation.plan.gpu
    return (option.iteration_seconds, gpu.count, tuple(sorted(gpu.skus)), option.placement_key, option.candidate_id)


class GPUOnlyPolicy:
    name = "GPUOnly"

    def rank(self, snapshot, job, evaluations):
        gpu_candidates = [item for item in evaluations if item.gpu_visible and item.option.iteration_seconds is not None]
        # One GPU-only preference. The scheduler still subjects it to the hard gate.
        return tuple(RankedChoice(item) for item in sorted(gpu_candidates, key=_gpu_key)[:1])


class SequentialPolicy:
    name = "Sequential"

    def rank(self, snapshot, job, evaluations):
        gpu_candidates = [item for item in evaluations if item.gpu_visible and item.option.iteration_seconds is not None]
        return tuple(RankedChoice(item) for item in sorted(gpu_candidates, key=_gpu_key))


@dataclass(frozen=True, slots=True)
class HeraJointPolicy:
    config: SchedulerConfig
    fragmentation: FragmentationEstimator = field(default_factory=FragmentationEstimator)
    name = "HeraJoint"

    def rank(self, snapshot: ResourceSnapshot, job: Job, evaluations):
        eligible = [item for item in evaluations if item.eligible]
        if not eligible or job.remaining_optimizer_steps == 0:
            return ()
        capacities = snapshot.capacity_limits()
        before = self.fragmentation.observe(snapshot)
        ranked = []
        for item in eligible:
            ratios = self._pressure(item.feasibility, capacities)
            progress = min(1.0, self.config.horizon_seconds /
                           item.option.iteration_seconds / job.remaining_optimizer_steps)
            weights = self.config.weights
            score = Score(
                progress, weights.cpu * ratios[ResourceKind.CPU], weights.ram * ratios[ResourceKind.HOST_RAM],
                weights.bandwidth * ratios[ResourceKind.BANDWIDTH],
                weights.fragmentation * self.fragmentation.marginal_loss(item.option, snapshot, before),
                0.0,
            )
            ranked.append(RankedChoice(item, score))
        return tuple(sorted(ranked, key=lambda item: (-item.score.total, _gpu_key(item.evaluation))))

    @staticmethod
    def _pressure(report, capacities):
        ratios = {kind: 0.0 for kind in (ResourceKind.CPU, ResourceKind.HOST_RAM, ResourceKind.BANDWIDTH)}
        for claim in report.claims:
            if claim.key.kind not in ratios or not claim.amount:
                continue
            if claim.key.kind != ResourceKind.BANDWIDTH and claim.key.domain_id is not None:
                continue  # Child NUMA amount is already included in its node claim.
            ratios[claim.key.kind] += claim.amount / capacities[claim.key]
        return ratios
