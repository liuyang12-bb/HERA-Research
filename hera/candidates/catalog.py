"""Generate bounded candidates using exact physical evidence bindings."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from itertools import islice, zip_longest

from hera.models import (
    AllocationCandidate, CPURequirement, EvidenceSource, EvidenceStatus, ExecutionPlan,
    HostMemoryRequirement, Job, PerformancePrediction, RequirementBinding, ResourceEvidence,
    ResourceRequirements, ResourceScope, ScopeKind, Unit, VRAMRequirement,
)
from hera.models.workload import identity, positive_int
from hera.placement import JointPlacementOptimizer, PlacementIntent
from hera.profiles import CandidateProfile
from hera.resources import ResourceSnapshot


def _without_provenance(value):
    if isinstance(value, dict):
        return {key: _without_provenance(item) for key, item in value.items() if key not in ("source", "reason")}
    if isinstance(value, (tuple, list)):
        return [_without_provenance(item) for item in value]
    return value


def _record_signature(requirements, prediction):
    data = asdict(requirements)
    for key in ("cpu", "host_memory", "vram", "bandwidth"):
        if data[key] is not None:
            data[key] = sorted(data[key], key=lambda row: row["requirement_id"])
    return _without_provenance(data), _without_provenance(asdict(prediction))


def _sources(sources):
    return tuple(sorted(set(sources), key=lambda s: (s.system, s.revision, s.locator, s.query_key, s.version)))


@dataclass(frozen=True, slots=True)
class PlanOption:
    plan: ExecutionPlan
    intent: PlacementIntent = PlacementIntent()


@dataclass(frozen=True, slots=True)
class PlacementEvidence:
    plan_system: str
    requirements: ResourceRequirements
    prediction: PerformancePrediction
    sources: tuple[EvidenceSource, ...] = ()

    def __post_init__(self):
        binding = self.requirements.binding
        if not self.plan_system or (self.prediction.plan_id, self.prediction.placement_id) != (
            binding.plan_id, binding.placement_id
        ):
            raise ValueError("Performance and resource evidence must identify the same plan and placement")
        amounts = [*(item.reserved for item in self.requirements.cpu),
                   *(item.peak for item in self.requirements.host_memory),
                   *(item.peak for item in self.requirements.vram),
                   *(item.rate for item in self.requirements.bandwidth or ())]
        auxiliary = [*(item.worker_threads for item in self.requirements.cpu),
                     *(item.cpu_work for item in self.requirements.cpu),
                     *(item.cpu_rate for item in self.requirements.cpu),
                     *(item.resident for item in self.requirements.host_memory),
                     *(item.pinned for item in self.requirements.host_memory)]
        origins = tuple(item.source for item in (*amounts, *auxiliary) if item is not None)
        object.__setattr__(self, "sources", _sources((
            *self.sources, *origins, binding.source, self.prediction.iteration_time.source,
            self.prediction.throughput.source,
        )))


class EvidenceCatalog:
    """Select only exact source, plan and physical placement keys."""

    def __init__(self, records=()):
        buckets = defaultdict(list)
        for record in records:
            binding = record.requirements.binding
            buckets[record.plan_system, binding.plan_id, binding.placement_id].append(record)
        self._records = {key: tuple(rows) for key, rows in buckets.items()}

    def resolve(self, system, plan_id, placement_id):
        return self._records.get((system, plan_id, placement_id), ())


@dataclass(frozen=True, slots=True)
class GeneratedCandidate:
    allocation: AllocationCandidate
    prediction: PerformancePrediction
    sources: tuple[EvidenceSource, ...]
    ambiguity: str | None = None
    candidate_id: str = field(init=False)

    def __post_init__(self):
        plan = self.allocation.plan
        placement = self.allocation.placement
        if (self.prediction.plan_id, self.prediction.placement_id) != (plan.plan_id, placement.placement_id):
            raise ValueError("Generated performance must be bound to this candidate")
        object.__setattr__(self, "sources", _sources((plan.source, *self.sources)))
        evidence = _record_signature(self.allocation.requirements, self.prediction)
        object.__setattr__(self, "candidate_id", identity(
            "hera-candidate", 1, self.allocation.job.job_id, plan.source.system,
            plan.plan_id, placement.placement_id, *evidence, self.ambiguity,
        ))

    @property
    def iteration_seconds(self) -> float | None:
        timing = self.prediction.iteration_time
        if self.ambiguity or timing.status not in (
            EvidenceStatus.EXACT, EvidenceStatus.MEASURED, EvidenceStatus.ESTIMATED
        ):
            return None
        return timing.value

    @property
    def placement_key(self):
        return tuple(sorted((node.node_id, tuple(rank.gpu_id for rank in node.ranks))
                            for node in self.allocation.placement.nodes))


@dataclass(frozen=True, slots=True)
class ProfileCandidate:
    """Archive projection. This type cannot be passed to the resource ledger."""

    candidate_id: str
    profile: CandidateProfile
    sources: tuple[EvidenceSource, ...]


@dataclass(frozen=True, slots=True)
class CandidateSet:
    options: tuple[GeneratedCandidate, ...]
    explored_branches: int
    search_limited: bool
    total_before_top_k: int


class CandidateGenerator:
    def __init__(self, *, top_k: int, placements_per_plan: int, search_budget: int,
                 optimizer: JointPlacementOptimizer | None = None):
        positive_int(top_k, "top_k")
        positive_int(placements_per_plan, "placements_per_plan")
        positive_int(search_budget, "search_budget")
        self.top_k = top_k
        self.placements_per_plan = placements_per_plan
        self.search_budget = search_budget
        self.optimizer = optimizer if optimizer is not None else JointPlacementOptimizer()

    def generate(self, job: Job, catalog, inventory: ResourceSnapshot, evidence: EvidenceCatalog) -> CandidateSet:
        by_plan = defaultdict(dict)
        visited = 0
        limited = False
        matching = [record for record in catalog if record.plan.workload.key == job.workload.key]
        if len({record.plan.batch.global_samples for record in matching}) > 1:
            raise ValueError("One job cannot compare different global optimizer-step batch sizes")
        for record in matching:
            plan = record.plan
            search = self.optimizer.propose(plan, inventory, record.intent,
                                            limit=self.placements_per_plan, search_budget=self.search_budget)
            visited += search.explored_branches
            limited |= search.budget_reached
            options = by_plan[plan.source.system, plan.plan_id]
            for placement in search.placements:
                source = evidence.resolve(plan.source.system, plan.plan_id, placement.placement_id)
                option = self._bind(job, plan, placement, source)
                previous = options.get(option.candidate_id)
                if previous is not None:
                    option = replace(previous, sources=(*previous.sources, *option.sources))
                options[option.candidate_id] = option
        ordered = [sorted(by_plan[key].values(), key=lambda c: (c.placement_key, c.candidate_id))
                   for key in sorted(by_plan)]
        round_robin = (option for cohort in zip_longest(*ordered) for option in cohort if option is not None)
        chosen = tuple(islice(round_robin, self.top_k))
        total = sum(map(len, ordered))
        return CandidateSet(chosen, visited, limited or total > self.top_k, total)

    @staticmethod
    def _bind(job, plan, placement, records):
        sources = tuple(source for record in records for source in record.sources)
        if records:
            first = records[0]
            same = _record_signature(first.requirements, first.prediction)
            if all(_record_signature(record.requirements, record.prediction) == same for record in records[1:]):
                return GeneratedCandidate(
                    AllocationCandidate(job, plan, placement, first.requirements), first.prediction, sources,
                )
        reason = "Conflicting exact binding evidence" if records else "No exact binding evidence"
        source = plan.source
        binding = RequirementBinding(plan.plan_id, placement.placement_id, "unverified", source)
        requirements = ResourceRequirements(
            binding,
            tuple(CPURequirement(f"cpu/{node.node_id}", ResourceScope(ScopeKind.NODE, node.node_id),
                                 ResourceEvidence.unknown(Unit.MILLICORES, source, reason))
                  for node in placement.nodes),
            tuple(HostMemoryRequirement(f"ram/{node.node_id}", ResourceScope(ScopeKind.NODE, node.node_id),
                                        ResourceEvidence.unknown(Unit.RAM_BYTES, source, reason))
                  for node in placement.nodes),
            tuple(VRAMRequirement(f"vram/{rank.gpu_id}", rank.gpu_id,
                                  ResourceEvidence.unknown(Unit.VRAM_BYTES, source, reason))
                  for node in placement.nodes for rank in node.ranks),
            None,
        )
        prediction = PerformancePrediction(
            "unverified", ResourceEvidence.unknown(Unit.SECONDS_PER_STEP, source, reason),
            ResourceEvidence.unknown(Unit.SAMPLES_PER_SECOND, source, reason),
            plan.plan_id, placement.placement_id,
        )
        return GeneratedCandidate(AllocationCandidate(job, plan, placement, requirements),
                                  prediction, sources, reason if records else None)

    @staticmethod
    def project(profiles, *, top_k: int | None = None) -> tuple[ProfileCandidate, ...]:
        """Retain source projections separately, without fabricating a plan, GPU or requirement."""
        if top_k is not None:
            positive_int(top_k, "profile top_k")
        records = {}
        for profile in profiles:
            key = tuple(sorted((name, value) for name, value in profile.source.query_key
                               if name not in ("source_line", "row_index")))
            candidate_id = identity(
                "archive-candidate", 1, profile.source.system, profile.source.revision, key,
                profile.model, profile.gpu_sku, profile.gpu_count, profile.placement, profile.raw_plan,
                profile.parallelism, profile.batch_samples, profile.batch_kind, profile.cpu_threads_per_gpu.value,
                profile.record_status, profile.prediction.iteration_time.value, profile.prediction.throughput.value,
            )
            previous = records.get(candidate_id)
            sources = _sources((*previous.sources, profile.source)) if previous else (profile.source,)
            if previous:
                ambiguous = profile.ambiguous_latency or previous.profile.ambiguous_latency
                if previous.profile.source == sources[0]:
                    profile = previous.profile
                profile = replace(profile, ambiguous_latency=ambiguous)
            records[candidate_id] = ProfileCandidate(candidate_id, profile, sources)
        return tuple(records[key] for key in sorted(records)[:top_k])
