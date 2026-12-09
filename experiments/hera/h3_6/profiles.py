"""Bind H3.5 solo measurements and an explicitly simulation-only reservation."""
from hashlib import sha256
from math import isfinite
from pathlib import Path

from benchmark.fixture import ROOT
from benchmark.shared_profiles import ProfileRecord, ProfileSource, Provenance, SharedProfileProvider
from experiments.hera.h2_9_2.resource_fixture import Submission
from experiments.hera.h3_3.run import read
from hera.catalog import CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration,
                         GPUGroup, Job, Parallelism, ResourceEvidence, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import GPUDevice, NodeResources, ParentCPUBudget, ResourceSnapshot

FROZEN = Path(__file__).with_name("frozen.json")
LOCATOR = FROZEN.relative_to(ROOT).as_posix()
REPO = "liuyang12-bb/HERA-Research"
UNIT = Unit.PARENT_CPU_BUDGET_BASIS_POINTS
ROLE = "single-node"
PLANS = ("normal", "cpu-lean")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_measurements(frozen):
    source = ROOT / frozen["source_profiles"]
    archive = read(source)
    rows = {row["plan_name"]: row for row in archive["profiles"] if row["scope"] == "SOLO"}
    if set(rows) != set(PLANS) or len(archive["profiles"]) != len(PLANS) or archive["alpha_pair"] is not None:
        raise ValueError("Expected the two H3.5 solo profiles and no pair measurement")
    normal, lean = (rows[key] for key in PLANS)
    for key in ("device", "dataset", "runtime", "workload", "host_label"):
        if normal[key] != lean[key]:
            raise ValueError(f"Mismatched solo identity: {key}")
    for key in ("workload_id", "gpu_configuration_id", "placement_id"):
        if normal["binding"][key] != lean["binding"][key]:
            raise ValueError(f"Mismatched H3.5 binding: {key}")
    if normal["binding"]["plan_id"] == lean["binding"]["plan_id"]:
        raise ValueError("The measured control plans need distinct identities")
    if normal["control"]["parent"] != lean["control"]["parent"]:
        raise ValueError("The two measurements need the same CPU parent")
    for key, row in rows.items():
        cpu = row["control"]
        if (row["source_class"] != "MEASURED_TRAINING" or row["device"]["count"] != 1
                or cpu["unit"] != "windows_job_cycle_basis_points"
                or cpu["child_readback_bp"] != cpu["child_requested_bp"]
                or any(bound is not None for bound in row["certified_upper_bounds"].values())
                or len(row["replicates"]) != 3):
            raise ValueError("Only matched solo results with original deployment UNKNOWNs are supported")
        for repeat in row["replicates"]:
            raw = source.parent / "raw" / repeat["source_file"]
            if digest(raw) != repeat["source_sha256"]:
                raise ValueError(f"H3.5 repeat digest differs: {raw.name}")
            group = read(raw)
            workers = [w for w in group["workers"] if w["worker_id"] == repeat["worker"]]
            if len(workers) != 1 or workers[0]["plan_name"] != key or len(workers[0]["steps"]) != frozen["optimizer_steps"]:
                raise ValueError(f"H3.5 repeat is outside the declared workload: {raw.name}")
        time = row["stats"]["steady_wall_s"]["median"]
        if not isfinite(time) or time <= 0:
            raise ValueError("Solo time needs a finite positive median")
    return rows, archive, digest(source)


def inventory(frozen, sku, cards):
    cfg = frozen["virtual_inventory"]
    simulation = EvidenceSource("H2_8_EXPLICIT_PROFILE_SIMULATION", digest(FROZEN), LOCATOR)
    nodes = []
    for index in range(frozen["nodes"]):
        node = f"n{index}"
        devices = tuple(GPUDevice(f"virtual-{node}/g{slot}", sku, certified(cfg["vram_bytes"], Unit.VRAM_BYTES, simulation))
                        for slot in range(cards))
        pool = ParentCPUBudget(f"virtual-{node}/host-parent",
                               certified(cfg["parent_cpu_budget_basis_points"], UNIT, simulation))
        nodes.append(NodeResources(node, devices, certified(cfg["cpu_millicores"], Unit.MILLICORES, simulation),
                                   certified(cfg["host_ram_bytes"], Unit.RAM_BYTES, simulation), (), simulation,
                                   parent_cpu_budget=pool))
    return ResourceSnapshot(0, f"h3.6-virtual-{cards}-slot-{digest(FROZEN)}", tuple(nodes), ())


def profiles(frozen, measured, measured_hash, gamma):
    normal = measured["normal"]
    semantics = normal["workload"]
    sku = normal["device"]["sku"]
    measured_file = frozen["source_profiles"]
    simulation = EvidenceSource("H2_8_EXPLICIT_PROFILE_SIMULATION", digest(FROZEN), LOCATOR)
    source = EvidenceSource("MEASURED_TRAINING", measured_hash, measured_file)
    workload = WorkloadFingerprint(semantics["model"], normal["binding"]["workload_id"],
                                   identity("h36-dataset", 1, normal["dataset"], normal["binding"]["workload_id"]),
                                   semantics["precision"], semantics["optimizer"], "h3.5-fixed-resnet18-cifar-v1", source)
    gpu = GPUConfiguration((GPUGroup(ROLE, sku, 1),), "one-node-one-gpu")
    batch = BatchSemantics(semantics["global_batch"], semantics["microbatch"], semantics["accumulation"])
    contract = frozen["simulation_contract"]
    records = {}
    scope = "Four virtual nodes with a same-SKU timing transfer and non-overcommitted parent budget policy"
    for key, row in measured.items():
        share = contract["parent_cpu_budget_basis_points"][key]
        plan_source = EvidenceSource(source.system, source.revision, source.locator,
                                     (("measured_plan_id", row["binding"]["plan_id"]),))
        plan = ExecutionPlan(workload, gpu, batch, Parallelism(1, 1, 1), "pytorch", row["runtime"]["torch"],
                             identity("h36-physical-layout", 1, row["binding"]["gpu_configuration_id"]),
                             identity("h36-cpu-control", 1, row["binding"]["plan_id"], row["control"]),
                             key, simulation)
        solo = row["stats"]["steady_wall_s"]["median"]
        multiplier = gamma if key == "cpu-lean" else 1.0
        status = EvidenceStatus.ESTIMATED if key == "cpu-lean" and gamma != 1 else EvidenceStatus.MEASURED
        timing = ResourceEvidence(Unit.SECONDS_PER_STEP, status, simulation if status == EvidenceStatus.ESTIMATED
                                  else plan_source, value=solo * multiplier / frozen["optimizer_steps"])
        rank = RankEnvelope(ROLE, certified(contract["cpu_millicores"], Unit.MILLICORES, simulation),
                            certified(contract["host_ram_bytes"], Unit.RAM_BYTES, simulation),
                            certified(contract["vram_bytes"], Unit.VRAM_BYTES, simulation))
        template = CandidateTemplate(plan, (rank,), timing, parent_cpu_budget=certified(share, UNIT, simulation))
        fields = {}
        for name, value, unit, conversion, category in (
            ("solo_steady_wall_s", solo, "s", "median of three H3.5 solo runs", ProfileSource.SOURCE_MEASURED),
            ("measured_device", row["device"], "device", "as recorded on the physical host", ProfileSource.SOURCE_MEASURED),
            ("measured_binding", row["binding"], "identity", "H3.5 identity of the solo measurement", ProfileSource.SOURCE_MEASURED),
            ("windows_child_cap", row["control"], row["control"]["unit"], "native request/readback",
             ProfileSource.SOURCE_MEASURED),
            ("cpu_tree_seconds", row["stats"]["cpu_tree_seconds"], "cpu_seconds", "H3.5 repeat statistics",
             ProfileSource.SOURCE_MEASURED),
            ("average_cpu_use", row["stats"]["cpu_seconds_per_wall_second"], "cpu_seconds/wall_second",
             "H3.5 repeat statistics", ProfileSource.SOURCE_MEASURED),
            ("parent_cpu_budget", share, UNIT, "policy assignment scoped to each virtual node parent",
             ProfileSource.SYNTHETIC_ASSUMPTION),
            ("lean_delay_multiplier", multiplier, "ratio", "fixed for every lean execution in the scenario",
             ProfileSource.SYNTHETIC_ASSUMPTION),
            ("step_time_s", timing.value, "s/step", "solo median × fixed multiplier / 30",
             ProfileSource.PROJECT_MODEL_ESTIMATE),
            ("certified_deployment_bounds", None, "n/a", "no certified deployment upper bounds", ProfileSource.UNKNOWN),
            ("alpha_pair", None, "ratio", "no observation on two independent GPUs", ProfileSource.UNKNOWN),
        ):
            archived = category in (ProfileSource.SOURCE_MEASURED, ProfileSource.UNKNOWN)
            fields[name] = Provenance(category, REPO, measured_hash if archived else simulation.revision,
                                      measured_file if archived else LOCATOR, f"{key}/{name}", value, unit,
                                      conversion, scope)
        query = ("resnet18", "cifar", batch.global_samples, sku, 1, 1)
        records[key] = ProfileRecord(template, semantics["model"], query, fields)
    return records, workload


def view(record):
    """Each native view has its own singleton query namespace."""
    provider = SharedProfileProvider((record,))
    return provider.view((record.plan_id,), (record.plan_id,), f"h3.6-static-{record.template.plan.strategy}")


def trace(frozen, workload):
    return tuple(Submission(frozen["arrival_s"], workload.model_revision,
                            Job(f"j{i:02}", workload, frozen["optimizer_steps"], workload.source))
                 for i in range(frozen["jobs"]))


def theory(frozen, measured, cpu_cost):
    normal, lean = (measured[key]["stats"]["steady_wall_s"]["median"] for key in PLANS)
    ratio = lean / normal
    return {
        "solo_median_s": {"normal": normal, "cpu-lean": lean}, "ratio_of_solo_medians": ratio,
        "alpha_pair": None, "normal_waves": [4, 4, 4], "lean_waves": [8, 4],
        "batch_improvement_gamma_lt": 1.5 / ratio,
        "score_normal_empty_two_slot": 1 - cpu_cost,
        "score_lean_gamma_lt": 1 / ((1 - cpu_cost) * ratio),
        "by_gamma": {f"{gamma:.2f}": {"normal_mean_jct_s": 2 * normal, "normal_makespan_s": 3 * normal,
                                     "lean_mean_jct_s": 4 / 3 * lean * gamma, "lean_makespan_s": 2 * lean * gamma,
                                     "lean_empty_two_slot_score": normal / (lean * gamma)}
                     for gamma in frozen["gamma"]},
    }
