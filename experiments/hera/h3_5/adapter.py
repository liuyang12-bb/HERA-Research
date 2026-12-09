"""Translate validated solo observations into exact-GPU HERA catalog entries."""
from hera.catalog import CandidateCatalog, CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration, GPUGroup,
                         NodePlacement, Parallelism, PlacedNode, RankPlacement, ResourceEvidence, Unit,
                         WorkloadFingerprint)
from hera.models.workload import identity

from experiments.hera.h3_5.profiles import canonical, require


UNITS = {"cpu_millicores": Unit.MILLICORES, "host_ram_bytes": Unit.RAM_BYTES, "vram_bytes": Unit.VRAM_BYTES}


def cpu_host_gpu_requirements(observation, source, simulation):
    if simulation is None:
        return tuple(ResourceEvidence.unknown(unit, source, "H3.5 observations give no deployment upper bound")
                     for unit in UNITS.values())
    require(simulation.get("observed_placement_id")==observation["binding"]["placement_id"]
            and simulation.get("data_class")=="EXPLICIT_SIMULATION_RESERVATION", "Simulation contract is outside this placement")
    reason = simulation.get("basis", {})
    values = [simulation.get(name) for name in UNITS]
    require(all(type(v) is int and v>0 for v in values) and all(reason.get(name) for name in UNITS),
            "Explicit positive resource claims and per-resource unit bases are required")
    evidence = EvidenceSource("SYNTHETIC_FIXTURE", identity("h35-simulation-contract", 1, canonical(simulation)),
                              "H3.5 caller-declared simulation reservation", source.query_key)
    return tuple(certified(value, unit, evidence) for value, unit in zip(values, UNITS.values(), strict=True))


def templates_for_device(profiles, inventory, gpu_uuid, *, simulation=None):
    """Accept an exact physical UUID/SKU pair. Predictor provenance stays measured in both modes."""
    target = [(node, gpu) for node in inventory.nodes for gpu in node.gpus if gpu.gpu_id==gpu_uuid]
    require(len(target)==1, "Use the exact device UUID in the replay inventory")
    node, gpu = target[0]
    selected = [p for p in profiles if p["scope"]=="SOLO" and p["device"]["uuid"]==gpu_uuid]
    require(selected and all(p["device"]["sku"]==gpu.sku and p["device"]["count"]==1
                             and p["source_class"]=="MEASURED_TRAINING" for p in selected),
            "No exact solo measurement for this GPU UUID and SKU")
    require(len({p["binding"]["plan_id"] for p in selected})==len(selected), "Ambiguous measured-plan binding")
    if simulation is not None:
        require(set(simulation)=={p["binding"]["plan_id"] for p in selected}, "Provide one contract for every measured plan")
    templates = []
    for p in selected:
        key = p["binding"]
        d = p["workload"]
        evidence = EvidenceSource("H3_5_MEASURED_TRAINING", key["plan_id"], "H3.5 validated observation catalog",
                                  (("measured_plan_id",key["plan_id"]), ("measured_placement_id",key["placement_id"]),
                                   *(("raw_sha256", row["source_sha256"]) for row in p["replicates"])))
        work_source = EvidenceSource("H3_5_MEASURED_TRAINING", key["workload_id"], "H3.5 workload identity")
        work = WorkloadFingerprint(d["model"], key["workload_id"], p["dataset"]["content_sha256"], d["precision"],
                                   d["optimizer"], "h35-cifar-pillow-and-fixed-bn@1", work_source)
        claims = None if simulation is None else simulation[key["plan_id"]]
        runtime = identity("h35-hera-runtime", 1, key["plan_id"], None if claims is None else canonical(claims))
        plan = ExecutionPlan(work, GPUConfiguration((GPUGroup("trainer", gpu.sku, 1),), "single-device"),
                             BatchSemantics(d["global_batch"],d["microbatch"],d["accumulation"]), Parallelism(1,1,1),
                             "pytorch", p["runtime"]["torch"], key["gpu_configuration_id"], runtime, p["plan_name"], evidence)
        placement = NodePlacement((PlacedNode("trainer",node.node_id,(RankPlacement(0,gpu_uuid,gpu.numa_id),)),),
                                  node.node_id, (), inventory.topology_revision, evidence)
        upper = cpu_host_gpu_requirements(p, evidence, claims)
        seconds = p["stats"]["step_s"]["median"]
        require(seconds is not None and seconds>0 and p["stats"]["step_s"]["n"]>0, "Missing solo step time")
        timing = ResourceEvidence(Unit.SECONDS_PER_STEP, EvidenceStatus.MEASURED, evidence, value=seconds)
        templates.append(CandidateTemplate(plan, (RankEnvelope("trainer", *upper),), timing,
                                            allowed_placements=frozenset((placement.placement_id,))))
    return CandidateCatalog(tuple(templates))
