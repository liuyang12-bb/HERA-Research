"""Read H2.5 observations and adapt exact identities to HERA without certifying them."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

from hera.candidates import EvidenceCatalog, PlacementEvidence, PlanOption
from hera.models import (
    CPURequirement, EvidenceSource, EvidenceStatus, HostMemoryRequirement,
    PerformancePrediction, RequirementBinding, ResourceEvidence, ResourceRequirements, ResourceScope, ScopeKind,
    Unit, VRAMRequirement,
)

from .profiles import COLLECTOR, METRICS, source_for, stat, validate


REPO = Path(__file__).resolve().parents[3]
FIXTURE_SOURCE = "H2_5_ONLY_RESERVATION_FIXTURE"


def _location(path):
    resolved = path.resolve()
    return resolved.relative_to(REPO).as_posix() if resolved.is_relative_to(REPO) else path.name


@dataclass(frozen=True, slots=True)
class ProfileGroup:
    binding: object
    phase: str
    records: tuple
    sources: tuple

    @property
    def profile(self):
        return self.records[0]

    def metric_summary(self, category, name):
        values = [row["metrics"][category][name]["value"] for row in self.records]
        observed = [value["mean"] if isinstance(value,dict) and "mean" in value else value for value in values]
        known = [v for v in observed if v is not None]
        return {"unit":self.profile["metrics"][category][name]["unit"],"repeats":len(values),
                "observed_repeats":len(known),"unknown_repeats":len(values)-len(known),
                "statistics":stat(known) if all(type(v) in (int,float) for v in known) else None}

    def coverage(self):
        row = self.profile
        return {"data_class":"MEASURED_TRAINING","phase":self.phase,"configuration":row["plan"]["name"],
                "model":row["workload"]["model"],"gpu_sku":row["device"]["sku"],"gpu_uuid":row["device"]["uuid"],
                "batch":row["plan"]["global_batch"],"microbatch":row["plan"]["microbatch"],"workers":row["plan"]["workers"],
                "pin_memory":row["plan"]["pin_memory"],**self.binding.keys(),
                "repeats":len(self.records),"raw_repeat_ids":"/".join(r["repeat_id"] for r in self.records),
                "scope":"OBSERVED_PROFILE_NO_DEPLOYMENT_CERTIFICATE"}


class RealProfileAdapter:
    def __init__(self, paths):
        grouped = defaultdict(list)
        seen_run_ids,seen_repeats = set(),set()
        for raw_path in paths:
            path = Path(raw_path)
            with gzip.open(path,"rt",encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    origin = source_for(row,_location(path))
                    bound = validate(row,origin)
                    key = (row["phase"],*bound.keys().values())
                    repeat = (*key,row["repeat_index"])
                    if row["run_id"] in seen_run_ids or repeat in seen_repeats:
                        raise ValueError("Duplicate raw run or repeated observation within an identity")
                    seen_run_ids.add(row["run_id"])
                    seen_repeats.add(repeat)
                    grouped[key].append((row,bound,origin))
        self.groups = tuple(
            ProfileGroup(group[0][1],key[0],tuple(item[0] for item in group),tuple(item[2] for item in group))
            for key,group in sorted(grouped.items())
        )

    def query(self, *, gpu_sku, gpu_uuid, phase="SOLO", model=None):
        return tuple(group for group in self.groups if group.phase==phase and group.profile["device"]["sku"]==gpu_sku
                     and group.profile["device"]["uuid"]==gpu_uuid
                     and (model is None or group.profile["workload"]["model"]==model))

    def get_catalog(self, *, gpu_sku, gpu_uuid, fixture=None):
        groups = self.query(gpu_sku=gpu_sku,gpu_uuid=gpu_uuid)
        plans, records = {}, []
        for group in groups:
            plan = group.binding.plan
            plans[plan.plan_id] = PlanOption(plan)
            records.append(_bind_profile(group,fixture))
        return tuple(plans.values()),EvidenceCatalog(records)


def _measured_summary(group, category, field, unit, origin, integer=False):
    data = group.metric_summary(category,field)["statistics"]
    if data is None:
        return ResourceEvidence.unknown(unit,origin,"Recorded quantity absent or not scalar")
    value = int(data["max"]) if integer else data["p50"]
    return ResourceEvidence(unit,EvidenceStatus.MEASURED,origin,value=value)


def _bind_profile(group, fixture):
    plan, place = group.binding.plan, group.binding.placement
    row = group.profile
    origin = group.sources[0]
    timing = _measured_summary(group,"performance","optimizer_step",Unit.SECONDS_PER_STEP,origin)
    throughput = (ResourceEvidence(Unit.SAMPLES_PER_SECOND,EvidenceStatus.MEASURED,origin,
                                   value=plan.batch.global_samples/timing.value)
                  if timing.value else ResourceEvidence.unknown(Unit.SAMPLES_PER_SECOND,origin,"No step time"))
    prediction = PerformancePrediction("H2.5 repeat median of step means",timing,throughput,plan.plan_id,place.placement_id)
    rank = ResourceScope(ScopeKind.RANK,0)
    mem = _measured_summary(group,"host_ram","process_tree_rss_peak",Unit.RAM_BYTES,origin,integer=True)
    vram = _measured_summary(group,"gpu","vram_allocated_peak",Unit.VRAM_BYTES,origin,integer=True)
    reservation = ResourceEvidence.unknown(Unit.MILLICORES,origin,"Native observed quota is not a HERA admission certificate")
    limits = None
    resource_source = origin
    if fixture is not None:
        resource_source = fixture
        reservation,mem,vram = fixture_demands(row,fixture)
        limits = ()  # Explicit fixture assumption: no managed bandwidth reservation for this local workload.
    requirements = ResourceRequirements(
        RequirementBinding(plan.plan_id,place.placement_id,"fixture-v1" if fixture else "observations-v1",resource_source),
        (CPURequirement("cpu",rank,reservation),),(HostMemoryRequirement("host",rank,mem),),
        (VRAMRequirement("vram",row["device"]["uuid"],vram),),limits,
    )
    return PlacementEvidence(COLLECTOR,requirements,prediction,group.sources)


def fixture_demands(row, source):
    """Use verified runtime control settings as explicit reservations in a hypothetical replay."""
    if source.system != FIXTURE_SOURCE or row["phase"] != "SOLO":
        raise ValueError("Only the H2.5 fixture may reserve from solo controls")
    native = row["plan"]["controls"]
    cpus = row["environment"]["cpu_affinity"]
    logical = row["environment"]["logical_cpus"]
    if native["cpu_unit"] == "millicores" and type(native["cpu_value"]) is int:
        cpu = min(native["cpu_value"],len(cpus)*1000)
    elif native["cpu_unit"]=="windows_job_cycle_basis_points" and type(native["cpu_value"]) is int:
        from math import ceil
        cpu = min(ceil(native["cpu_value"]*logical*1000/10000),len(cpus)*1000)
    else:
        cpu = None
    ram = native["memory_limit_bytes"]
    vram = row["metrics"]["gpu"]["allocator_limit"]["value"]

    def budget(unit, value):
        if type(value) is not int or value <= 0:
            return ResourceEvidence.unknown(unit,source,"Fixture requires a positive known control value")
        return ResourceEvidence(unit,EvidenceStatus.EXACT,source,value=value,certified_lower=value,certified_upper=value)

    return budget(Unit.MILLICORES,cpu),budget(Unit.RAM_BYTES,ram),budget(Unit.VRAM_BYTES,vram)


def coverage_rows(adapter):
    for group in adapter.groups:
        result = group.coverage()
        for cat,fields in METRICS.items():
            for name in fields:
                metrics = group.metric_summary(cat,name)
                result[f"{cat}_{name}_known_repeats"] = metrics["observed_repeats"]
                for key in ("mean","p50","p95","min","max"):
                    result[f"{cat}_{name}_{key}"] = metrics["statistics"][key] if metrics["statistics"] is not None else None
        yield result
