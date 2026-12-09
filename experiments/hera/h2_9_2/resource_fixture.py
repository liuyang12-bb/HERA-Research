"""Frozen synthetic workload, scoped plans and one-SKU inventory."""
from dataclasses import dataclass

from benchmark.fixture import GIB
from hera.catalog import CandidateCatalog, CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, ExecutionPlan, GPUConfiguration,
                         GPUGroup, Job, Parallelism, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot

SOURCE = EvidenceSource("SYNTHETIC_FIXTURE", "h292-v1", "experiments/hera/h2_9_2/design.json")


@dataclass(frozen=True)
class Submission:
    arrival: int
    kind: str
    job: Job


def build(spec, condition):
    if spec["profile_evidence"] != "SYNTHETIC_FIXTURE" or (spec["nodes"], spec["gpus_per_node"]) != (4, 2):
        raise ValueError("The common resource fixture is four synthetic two-card nodes")
    if not 12 <= len(spec["trace"]) <= 16 or len(spec["workloads"]) != 2:
        raise ValueError("The fixed evaluation has two workloads and 12–16 jobs")
    capacity = spec["capacities"][condition]
    sku, batch, micro = spec["gpu_sku"], spec["batch"], spec["microbatch"]
    nodes = []
    for i in range(spec["nodes"]):
        name = f"n{i}"
        available = {**capacity, **capacity.get("node_overrides", {}).get(name, {})}
        cards = tuple(GPUDevice(f"{name}/g{g}", sku, certified(spec["vram_gib_per_gpu"] * GIB,
                                                               Unit.VRAM_BYTES, SOURCE))
                      for g in range(spec["gpus_per_node"]))
        nodes.append(NodeResources(name, cards, certified(available["cpu_m"], Unit.MILLICORES, SOURCE),
                                   certified(available["ram_gib"] * GIB, Unit.RAM_BYTES, SOURCE), (), SOURCE))
    snapshot = ResourceSnapshot(0, f"h292-v1-{condition}", tuple(nodes), ())
    works, templates = {}, {}
    for kind, family in spec["workloads"].items():
        fingerprint = WorkloadFingerprint(kind, identity("h292-model", 1, kind), "fixed-step-fixture",
                                          "synthetic", "fixed-optimizer", "h292-v1", SOURCE)
        works[kind] = fingerprint
        keys = []
        for row in family["plans"]:
            plan_id, g = row["id"], row["gpu"]
            if plan_id in templates or g not in (1, 2) or batch % (micro * g):
                raise ValueError("Invalid synthetic plan identity or batch shape")
            gpu = GPUConfiguration((GPUGroup("dp", sku, g),), "single-node")
            plan = ExecutionPlan(fingerprint, gpu, BatchSemantics(batch, micro, batch // (micro * g)),
                                 Parallelism(1, g, 1), "synthetic-profile", "v1",
                                 identity("h292-dp", 1, g), identity("h292-plan", 1, row), plan_id, SOURCE)
            rank = RankEnvelope("dp", certified(row["cpu_m_per_rank"], Unit.MILLICORES, SOURCE),
                                certified(row["ram_gib_per_rank"] * GIB, Unit.RAM_BYTES, SOURCE),
                                certified(row["vram_gib_per_rank"] * GIB, Unit.VRAM_BYTES, SOURCE))
            templates[plan_id] = CandidateTemplate(
                plan, (rank,), certified(row["step_s"], Unit.SECONDS_PER_STEP, SOURCE))
            keys.append(plan_id)
        if not 2 <= len(keys) <= 3 or not set(family["rubick_visible_offer"]) <= set(keys):
            raise ValueError("Unexpected candidate catalog or unbound Rubick offer")
    last = 0
    submissions = []
    for i, (at, kind, steps) in enumerate(spec["trace"]):
        if at < last or type(steps) is not int or steps <= 0:
            raise ValueError("Arrivals must be ordered and work is a positive optimizer-step count")
        submissions.append(Submission(at, kind, Job(f"j{i:02}", works[kind], steps, SOURCE)))
        last = at
    return snapshot, CandidateCatalog(tuple(templates.values())), templates, works, submissions
