"""SYNTHETIC_FIXTURE only. No physical capacities or training measurements."""

from dataclasses import dataclass

from hera.candidates import CandidateGenerator, EvidenceCatalog, PlacementEvidence, PlanOption
from hera.models import (
    BandwidthRequirement, BatchSemantics, CPURequirement, EvidenceSource, EvidenceStatus,
    ExecutionPlan, GPUConfiguration, GPUGroup, HostMemoryRequirement, Job, LinkKind, OffloadTarget,
    Parallelism, PerformancePrediction, RequirementBinding, ResourceEvidence, ResourceRequirements,
    ResourceScope, ScopeKind, Unit, VRAMRequirement, WorkloadFingerprint,
)
from hera.models.workload import identity
from hera.placement import JointPlacementOptimizer, LinkRoute, PlacementIntent
from hera.resources import BandwidthDomain, GPUDevice, NUMADomain, NodeResources, ResourceSnapshot
from hera.scheduler import ForecastDemand, FragmentationEstimator


GIB = 1024**3
SOURCE = EvidenceSource("SYNTHETIC_FIXTURE", "h2.2-v1", "experiments/hera/h2_2/fixtures.py")
GENERATOR = CandidateGenerator(top_k=24, placements_per_plan=24, search_budget=128)
ROUTE = LinkRoute(("a-rich", "b-compact"), ("net-ab",))


def certified(unit, value):
    return ResourceEvidence(unit, EvidenceStatus.EXACT, SOURCE, value, value, value)


def inventory():
    def domain(label, cpu, ram_gib):
        return NUMADomain(label, certified(Unit.MILLICORES, cpu), certified(Unit.RAM_BYTES, ram_gib * GIB))

    def node(label, sku, cpu, ram_gib, domains):
        return NodeResources(
            label,
            tuple(GPUDevice(f"{label}-{i}", sku, certified(Unit.VRAM_BYTES, 40 * GIB),
                            str(i) if domains else None, f"pcie-{label}") for i in range(2)),
            certified(Unit.MILLICORES, cpu), certified(Unit.RAM_BYTES, ram_gib * GIB), domains, SOURCE,
        )

    nodes = (
        node("a-rich", "A40", 8000, 24, (domain("0", 4000, 12), domain("1", 4000, 12))),
        node("b-compact", "A40", 4000, 8, ()),
        node("c-accelerated", "A100", 6000, 16, (domain("0", 3000, 8), domain("1", 3000, 8))),
    )
    links = tuple(BandwidthDomain(f"pcie-{n.node_id}", LinkKind.PCIE,
                                  certified(Unit.BYTES_PER_SECOND, 5_000_000_000), (n.node_id,))
                  for n in nodes)
    network = BandwidthDomain("net-ab", LinkKind.NETWORK,
                              certified(Unit.BYTES_PER_SECOND, 8_000_000_000), ROUTE.node_ids)
    return ResourceSnapshot(0, "h2.2-synthetic-topology-v1", nodes, (*links, network))


@dataclass(frozen=True, slots=True)
class Recipe:
    name: str
    sku: str
    cards_by_role: tuple[int, ...]
    cpu_per_rank: int
    ram_gib_per_rank: int
    seconds: float
    offload: bool = False


FLEX = Recipe("flex", "A40", (1,), 1000, 2, 4.5)
GANG = Recipe("gang", "A40", (2,), 3000, 7, 2.0)
FAST = Recipe("fast-host-heavy", "A100", (1,), 2300, 10, 0.75)
FALLBACK = Recipe("fallback", "A40", (1,), 1200, 3, 2.5)
NETWORK = Recipe("distributed", "A40", (1, 1), 1300, 3, 3.0)
OTHER = Recipe("other", "A100", (1,), 1500, 3, 2.25)
ACCEL_PAIR = Recipe("accelerated-pair", "A100", (2,), 2400, 5, 2.0)
OFFLOAD = Recipe("host-offload", "A40", (1,), 1500, 3, 2.75, True)


def _option(workload, recipe):
    groups = tuple(GPUGroup(f"role-{i}", recipe.sku, count) for i, count in enumerate(recipe.cards_by_role))
    gpu = GPUConfiguration(groups, "synthetic-shaped")
    distributed = len(recipe.cards_by_role) > 1
    plan = ExecutionPlan(
        workload, gpu, BatchSemantics(8, 4, 2), Parallelism(1, 1, gpu.count),
        "fixture", "1", identity("fixture-partition", 1, recipe.name),
        identity("fixture-options", 1, recipe.name), recipe.name, SOURCE,
        zero_stage=2 if recipe.offload else 0,
        offload_target=OffloadTarget.HOST if recipe.offload else OffloadTarget.NONE,
        required_link_kinds=(LinkKind.NETWORK,) if distributed else (),
    )
    return PlanOption(plan, PlacementIntent(routes=(ROUTE,) if distributed else ()))


def _authorize(plan, placement, recipe, snapshot):
    ranks = tuple(rank for node in placement.nodes for rank in node.ranks)
    link_catalog = {link.link_id: link.kind for link in snapshot.links}
    binding = RequirementBinding(plan.plan_id, placement.placement_id, "synthetic-demand-v1", SOURCE)
    demands = ResourceRequirements(
        binding,
        tuple(CPURequirement(f"cpu/{rank.rank}", ResourceScope(ScopeKind.RANK, rank.rank),
                             certified(Unit.MILLICORES, recipe.cpu_per_rank)) for rank in ranks),
        tuple(HostMemoryRequirement(f"ram/{rank.rank}", ResourceScope(ScopeKind.RANK, rank.rank),
                                    certified(Unit.RAM_BYTES, recipe.ram_gib_per_rank * GIB)) for rank in ranks),
        tuple(VRAMRequirement(f"vram/{rank.rank}", rank.gpu_id, certified(Unit.VRAM_BYTES, 10 * GIB))
              for rank in ranks),
        tuple(BandwidthRequirement(f"bw/{link_id}", link_id, link_catalog[link_id],
                                   certified(Unit.BYTES_PER_SECOND, 3_000_000_000 if link_id == "net-ab" else 2_000_000_000))
              for link_id in placement.link_ids),
    )
    performance = PerformancePrediction(
        "SYNTHETIC_FIXTURE", ResourceEvidence(Unit.SECONDS_PER_STEP, EvidenceStatus.EXACT, SOURCE, value=recipe.seconds),
        ResourceEvidence(Unit.SAMPLES_PER_SECOND, EvidenceStatus.EXACT, SOURCE, value=8 / recipe.seconds),
        plan.plan_id, placement.placement_id,
    )
    return PlacementEvidence(plan.source.system, demands, performance)


def build_job(owner, recipes, snapshot, steps=2):
    workload = WorkloadFingerprint(owner, identity("fixture-graph", 1, owner),
                                   "synthetic-input", "fixture-dtype", "synthetic-optimizer", "1", SOURCE)
    job = Job(owner, workload, steps, SOURCE)
    options = tuple(_option(workload, recipe) for recipe in recipes)
    evidence = []
    optimizer = JointPlacementOptimizer()
    for option, recipe in zip(options, recipes, strict=True):
        placements = optimizer.propose(option.plan, snapshot, option.intent, limit=24, search_budget=128)
        evidence.extend(_authorize(option.plan, placement, recipe, snapshot) for placement in placements.placements)
    return job, options, EvidenceCatalog(evidence)


def scenario(name):
    snapshot = inventory()
    workloads = {
        "fragmentation": (("flex", (FLEX,)), ("gang", (GANG,)), ("other", (OTHER,)), ("peer", (OFFLOAD,))),
        "competition": (("flex", (FLEX,)), ("gang", (GANG,)), ("cpu-choice", (FAST, FALLBACK, OFFLOAD)),
                        ("distributed", (NETWORK,)), ("accelerated", (ACCEL_PAIR,))),
    }[name]
    jobs = {}
    catalogs = {}
    for owner, recipes in workloads:
        job, options, evidence = build_job(owner, recipes, snapshot)
        jobs[owner] = job
        catalogs[owner] = options, evidence
    forecast = []
    for owner, recipe in (("reserve-rich-gang", GANG), ("reserve-accelerated", ACCEL_PAIR),
                          ("reserve-network-gang", NETWORK)):
        job, options, evidence = build_job(owner, (recipe,), snapshot)
        pool = GENERATOR.generate(job, options, snapshot, evidence)
        forecast.append(ForecastDemand(owner, pool.options, weight=1.0))

    def provider(job):
        options, evidence = catalogs[job.job_id]
        return GENERATOR.generate(job, options, snapshot, evidence)

    return snapshot, jobs, provider, FragmentationEstimator(forecast)
