"""Build explicitly modeled candidates from exact H2.6 solo observations."""

from dataclasses import asdict, dataclass, replace
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median

from experiments.hera.h2_5.profiles import source_for, validate
from experiments.hera.h2_5.real_adapter import ProfileGroup, _bind_profile
from hera.candidates import CandidateGenerator, EvidenceCatalog, PlacementEvidence, PlanOption
from hera.models import (CPURequirement, EvidenceSource, EvidenceStatus, GPUConfiguration, GPUGroup,
                         HostMemoryRequirement, PerformancePrediction, RequirementBinding, ResourceEvidence,
                         ResourceRequirements, ResourceScope, ScopeKind, Unit, VRAMRequirement)
from hera.placement import JointPlacementOptimizer
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot


ROOT = Path(__file__).resolve().parents[3]
DESIGN = Path(__file__).with_name("design.json")
MIB = 2**20
SIMULATION = "MEASURED_PROFILE_SIMULATION"
ASSUMPTIONS = (
    "H2.6 isolated single-GPU step performance is reused on each simulated GPU of this one device model.",
    "Equal isolated prediction across nodes and no additional CPU, memory, PCIe or GPU interference.",
    "Configured Windows rate is mapped to modeled CPU credits; Host RAM is a headroom-adjusted RSS reservation.",
    "Each simulated job reserves a single GPU ID exclusively; no managed link demand in this closed model.",
)


def exact(unit, value, source):
    return ResourceEvidence(unit, EvidenceStatus.EXACT, source, value=value, certified_lower=value, certified_upper=value)


def _value(row, group, field, unit):
    entry = row["metrics"][group][field]
    if entry["unit"] != unit or entry["status"] != "MEASURED" or entry["value"] is None:
        raise ValueError(f"Unsupported or UNKNOWN input metric: {group}.{field}")
    return entry["value"]


def _source(cfg, key, options=()):
    return EvidenceSource("H2_7_EXPLICIT_SIMULATION", str(cfg["version"]), DESIGN.relative_to(ROOT).as_posix(),
                          (("scope", key), *options))


def _ticks(seconds, tick_hz):
    return round(seconds * tick_hz) / tick_hz


@dataclass(frozen=True)
class Curve:
    model: str
    configuration: str
    plan: object
    observation: ProfileGroup
    calibration_rows: tuple
    seconds: float
    cpu: int
    ram: int
    vram: int
    execution_seconds: float
    execution_rss: int
    execution_vram: int
    execution_label: str

    def descriptor(self):
        row = self.observation.profile
        return {
            "data_class":SIMULATION, "modeled_plan_id":self.plan.plan_id, "configuration":self.configuration,
            "model":self.model, "measurement_source": {
                "data_class":row["data_class"], "archive":self.observation.sources[0].locator,
                **self.observation.binding.keys(), "raw_repeats":[
                    {"repeat_index":r["repeat_index"], "repeat_id":r["repeat_id"], "run_id":r["run_id"],
                     "mean_step_seconds":_value(r, "performance", "optimizer_step", "seconds_per_optimizer_step")["mean"],
                     "sampled_process_tree_rss_peak_bytes":_value(r,"host_ram","process_tree_rss_peak","bytes")}
                    for r in self.calibration_rows],
                "workload":row["workload"], "plan":row["plan"], "device":row["device"],
                "environment":row["environment"], "evidence":row["evidence"],
            },
            "applicability_assumptions":ASSUMPTIONS, "prediction_source":"median_calibration_repeat_step_means",
            "modeled_cpu_reservation_millicores":self.cpu, "modeled_ram_reservation_bytes":self.ram,
            "modeled_vram_reservation_bytes":self.vram, "modeled_step_seconds":self.seconds,
            "execution_source":self.execution_label, "execution_step_seconds":self.execution_seconds,
            "execution_observed_rss_bytes":self.execution_rss, "execution_observed_allocator_reserved_bytes":self.execution_vram,
        }


def read_groups(cfg, repo=ROOT):
    locator = cfg["profile_archive"]
    buckets = {}
    seen = set()
    with gzip.open(repo/locator, "rt", encoding="utf-8") as stream:
        for line in stream:
            envelope = json.loads(line)
            row = envelope["profile"]
            if envelope["experiment"] != "A" or row["phase"] != "SOLO":
                raise ValueError("Expected the unmodified H2.6 A solo archive")
            source = source_for(row, locator)
            bound = validate(row, source)
            key = tuple(bound.keys().values())
            unique = key, row["repeat_index"]
            if unique in seen:
                raise ValueError("Duplicate bound H2.6 repeat index")
            seen.add(unique)
            group = buckets.setdefault(key, [])
            group.append((row, source, bound))
    return tuple(
        ProfileGroup(items[0][2], "SOLO", tuple(item[0] for item in items), tuple(item[1] for item in items))
        for _, group in sorted(buckets.items()) if (items := sorted(group, key=lambda entry: entry[0]["repeat_index"]))
    )


def calibrate(groups, cfg, *, headroom=None, heldout=False):
    headroom = cfg["ram_rule"]["headroom"] if headroom is None else headroom
    tick_hz = cfg["timing"]["tick_hz"]
    rules = cfg["cpu_rule"]
    profile_device = groups[0].profile["device"]
    curves = []
    for group in groups:
        row = group.profile
        plan = row["plan"]
        env = row["environment"]
        native = plan["controls"]
        if (row["device"] != profile_device or env["logical_cpus"] != rules["reference_logical_processors"] or
                len(env["cpu_affinity"]) != rules["reference_affinity_count"] or
                native["cpu_unit"] != "windows_job_cycle_basis_points"):
            raise ValueError("CPU/GPU reference identity diverged from the frozen model")
        shown = tuple(r for r in group.records if not heldout or r["repeat_index"] != cfg["timing"]["hidden_repeat_index"])
        withheld = tuple(r for r in group.records if r not in shown)
        if len(group.records) != 5 or (heldout and len(withheld) != 1):
            raise ValueError("Primary and sensitivity curves require the complete paired five-repeat archive")
        means = [_value(r,"performance","optimizer_step","seconds_per_optimizer_step")["mean"] for r in shown]
        rss = [_value(r,"host_ram","process_tree_rss_peak","bytes") for r in shown]
        cpu = min(ceil(native["cpu_value"] * rules["reference_logical_processors"] * 1000 / 10000),
                  rules["reference_affinity_count"] * 1000)
        original = group.binding.plan
        evidence = _source(cfg, "profile_projection", (("physical_execution_plan", original.plan_id),
                           ("physical_placement", group.binding.placement.placement_id)))
        gpu = GPUConfiguration((GPUGroup("trainer",cfg["device_model"],1),),"one-exclusive-simulated-gpu")
        modeled = replace(original, gpu=gpu, source=evidence)
        t = _ticks(median(means), tick_hz)
        execution = (_ticks(_value(withheld[0],"performance","optimizer_step","seconds_per_optimizer_step")["mean"], tick_hz)
                     if heldout else t)
        window = withheld if heldout else shown
        peak_rss = max(_value(r,"host_ram","process_tree_rss_peak","bytes") for r in window)
        peak_vram = max(_value(r,"gpu","vram_reserved_peak","bytes") for r in window)
        label = f"hidden_repeat_{withheld[0]['repeat_id']}" if heldout else "same_discrete_curve_as_prediction"
        curves.append(Curve(row["workload"]["model"], plan["name"], modeled, group, shown, t, cpu,
                            ceil(max(rss) * headroom), plan["allocator_limit_bytes"], execution, peak_rss, peak_vram, label))
    return tuple(curves)


def snapshot(cfg, curves, condition, *, nodes=2, cards=2, factor=1):
    budgets = cfg["resource_conditions"][condition]
    sku = cfg["device_model"]
    total_vram = curves[0].observation.profile["device"]["vram_capacity_bytes"]
    source = _source(cfg, "modeled_cluster_capacity")
    inventory = []
    claims = []
    for i in range(nodes):
        node_id = f"node-{i:02d}"
        card_ids = tuple(f"{node_id}/gpu-{j:02d}" for j in range(cards))
        b = {key:factor*value for key,value in budgets[i % len(budgets)].items()}
        if (b["cpuCapacity"]-b["cpuBackground"] != b["cpuAvailable"] or
                b["ramCapacityMiB"]-b["ramBackgroundMiB"] != b["ramAvailableMiB"]):
            raise ValueError("Node budget must equal capacity minus fixed background")
        inventory.append(NodeResources(node_id,tuple(GPUDevice(card,sku,exact(Unit.VRAM_BYTES,total_vram,source))
                                                       for card in card_ids),
                                       exact(Unit.MILLICORES,b["cpuAvailable"],source),
                                       exact(Unit.RAM_BYTES,b["ramAvailableMiB"]*MIB,source),(),source))
        claims.append({"node_id":node_id,"gpu_ids":card_ids,"gpu_capacity_bytes_each":total_vram,**b})
    return ResourceSnapshot(0,f"h27-{nodes}x{cards}-{condition}",tuple(inventory),()), claims


class Catalog:
    def __init__(self, cfg, curves, inventory, scale):
        self.curves = {c.plan.plan_id:c for c in curves}
        self.scale = scale
        gpu_count = sum(len(node.gpus) for node in inventory.nodes)
        self.optimizer = JointPlacementOptimizer()
        per_model = max(sum(c.model == current.model for c in curves) for current in curves)
        self.generator = CandidateGenerator(top_k=per_model * gpu_count,
                                            placements_per_plan=gpu_count, search_budget=gpu_count,
                                            optimizer=self.optimizer)
        self.plans = tuple(PlanOption(c.plan) for c in curves)
        self.inventory = inventory
        self.positions = {}
        evidence = []
        for curve in curves:
            result = self.optimizer.propose(curve.plan, inventory, PlanOption(curve.plan).intent,
                                            limit=gpu_count, search_budget=gpu_count)
            if result.budget_reached or len(result.placements) != gpu_count:
                raise ValueError("Modeled single-GPU enumeration did not cover the whole cluster")
            for place in result.placements:
                record = self._bind(curve,place)
                evidence.append(record)
                self.positions[curve.plan.plan_id,place.placement_id] = {
                    "node_id":place.nodes[0].node_id,"gpu_id":place.nodes[0].ranks[0].gpu_id,
                    "modeled_placement_id":place.placement_id,"physical_placement_id":curve.observation.binding.placement.placement_id,
                    "physical_gpu_uuid":curve.observation.profile["device"]["uuid"],
                }
        self.evidence = EvidenceCatalog(evidence)

    def _bind(self, curve, place):
        source = curve.plan.source
        rank = ResourceScope(ScopeKind.RANK,0)
        device = place.nodes[0].ranks[0].gpu_id
        resources = ResourceRequirements(RequirementBinding(curve.plan.plan_id,place.placement_id,"h27-simulation-v1",source),
            (CPURequirement("modeled_cpu",rank,exact(Unit.MILLICORES,curve.cpu,source)),),
            (HostMemoryRequirement("modeled_ram",rank,exact(Unit.RAM_BYTES,curve.ram,source)),),
            (VRAMRequirement("modeled_vram",device,exact(Unit.VRAM_BYTES,curve.vram,source)),), ())
        seconds = curve.seconds*self.scale
        timing = exact(Unit.SECONDS_PER_STEP,seconds,source)
        prediction = PerformancePrediction("H2.7 simulation on the H2.6 measured curve",timing,
            exact(Unit.SAMPLES_PER_SECOND,curve.plan.batch.global_samples/seconds,source),
            curve.plan.plan_id,place.placement_id)
        return PlacementEvidence(source.system,resources,prediction,tuple(
            source_for(row,curve.observation.sources[0].locator) for row in curve.calibration_rows))

    def generate(self, job):
        options = self.generator.generate(job,self.plans,self.inventory,self.evidence)
        if options.search_limited:
            raise ValueError("Candidate search silently truncated")
        return options
