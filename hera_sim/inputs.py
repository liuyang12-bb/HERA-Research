"""Convert versioned JSON to the existing workload, topology and candidate models."""
from dataclasses import dataclass
from math import isfinite

from hera.catalog import CandidateCatalog, CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration,
                         GPUGroup, Job, LinkKind, OffloadTarget, Parallelism, ResourceEvidence, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import BandwidthDomain, GPUDevice, NodeResources, NUMADomain, ParentCPUBudget, ResourceSnapshot

from .config import read

PARENT_UNIT = Unit.PARENT_CPU_BUDGET_BASIS_POINTS


@dataclass(frozen=True, slots=True)
class Submission:
    arrival: float
    kind: str
    job: Job
    priority: float = 0.
    global_batch: int | None = None


@dataclass(frozen=True, slots=True)
class WorkloadInput:
    trace: tuple
    records: dict
    fingerprints: dict

    def catalog(self, menu=None):
        return CandidateCatalog(t for plans in self.records.values() for t in plans
                                if menu is None or t.plan.strategy == menu)


def _evidence(value, unit, source):
    return (ResourceEvidence.unknown(unit, source, "Value absent from the file input")
            if value is None else certified(value, unit, source))


def _contract(row, locator):
    if row.get("schema_version") != 1 or row.get("resource_class") not in {
        "SYNTHETIC_FIXTURE", "EXPLICIT_SIMULATION_RESERVATION"
    }:
        raise ValueError("Schema v1 needs an explicit simulation resource contract label")
    return EvidenceSource("H2_8_EXPLICIT_PROFILE_SIMULATION", identity("sim-input", 1, row), locator)


def parse_cluster(data, locator="cluster input"):
    source = _contract(data, locator)
    evidence = lambda value, unit: _evidence(value, unit, source)
    nodes = []
    for node in data["nodes"]:
        cards = tuple(GPUDevice(g["id"], g.get("sku"), evidence(g.get("vram_bytes"), Unit.VRAM_BYTES),
                                g.get("numa"), g.get("pcie")) for g in node["gpus"])
        domains = node.get("numa")
        if domains is not None:
            domains = tuple(NUMADomain(d["id"], evidence(d.get("cpu_m"), Unit.MILLICORES),
                                       evidence(d.get("ram_bytes"), Unit.RAM_BYTES)) for d in domains)
        parent = node.get("parent_cpu_budget")
        pool = None
        if parent is not None:
            pool = ParentCPUBudget(parent["id"], evidence(parent.get("capacity_basis_points"), PARENT_UNIT))
        nodes.append(NodeResources(node["id"], cards, evidence(node.get("cpu_m"), Unit.MILLICORES),
                                   evidence(node.get("ram_bytes"), Unit.RAM_BYTES), domains, source,
                                   parent_cpu_budget=pool))
    if not nodes:
        raise ValueError("A simulated cluster needs at least one node")
    links = tuple(BandwidthDomain(l["id"], LinkKind(l["kind"]), evidence(l.get("bytes_per_second"),
                                  Unit.BYTES_PER_SECOND), tuple(l["nodes"])) for l in data.get("links", ()))
    return ResourceSnapshot(0, source.revision, tuple(nodes), links)


def parse_workload(data, locator="workload input"):
    source = _contract(data, locator)
    records, works = {}, {}
    for kind, row in data["workload_types"].items():
        model = row["model"]
        works[kind] = work = WorkloadFingerprint(
            model, identity("sim-source-workload", 1, model, row["identity"]),
            identity("sim-input-semantics", 1, row["identity"], row["global_batch"]),
            row["dtype"], row["optimizer"], row["training_semantics"], source)
        records[kind] = tuple(_plan(row, p, work, source) for p in row["plans"])
        if len({t.plan.plan_id for t in records[kind]}) != len(records[kind]):
            raise ValueError(f"Duplicate input plan identity for {kind}")
    trace = []
    for j in data["jobs"]:
        arrival, priority = j["arrival_s"], j.get("priority", 0.)
        if type(arrival) not in (float, int) or not isfinite(arrival) or arrival < 0 or not isfinite(priority):
            raise ValueError("Invalid arrival or priority")
        if j["steps"] <= 0:
            raise ValueError("Each job needs positive optimizer work")
        kind = j["workload"]
        trace.append(Submission(arrival, kind, Job(j["id"], works[kind], j["steps"], source), priority,
                                data["workload_types"][kind]["global_batch"]))
    if not trace or len({j.job.job_id for j in trace}) != len(trace):
        raise ValueError("The trace needs distinct job IDs")
    return WorkloadInput(tuple(trace), records, works)


def _plan(row, raw, work, source):
    batch = BatchSemantics(row["global_batch"], raw["microbatch"], raw["accumulation"])
    groups, ranks = [], []
    for g in raw["groups"]:
        role = g["role"]
        groups.append(GPUGroup(role, g["sku"], g["count"]))
        ranks.append(RankEnvelope(role, _evidence(g.get("cpu_m"), Unit.MILLICORES, source),
                                  _evidence(g.get("ram_bytes"), Unit.RAM_BYTES, source),
                                  _evidence(g.get("vram_bytes"), Unit.VRAM_BYTES, source),
                                  _optional(g, "pcie_bytes_per_second", Unit.BYTES_PER_SECOND, source),
                                  g.get("local_numa", False)))
    gpu = GPUConfiguration(tuple(groups), raw.get("topology_class", "file-defined"))
    profile = raw["timing"]
    proven = profile["evidence"]
    if proven not in {"MEASURED_TRAINING_SOLO", "PUBLIC_PROFILE", "PUBLIC_ESTIMATED", "SYNTHETIC_PROFILE", "UNKNOWN"}:
        raise ValueError("Step time requires an explicit evidence class")
    locator = profile.get("locator", source.locator)
    timing_source = EvidenceSource(proven, profile.get("revision", source.revision), locator,
                                   tuple(tuple(p) for p in profile.get("key", ())))
    seconds = profile.get("seconds_per_step")
    if proven == "UNKNOWN":
        if seconds is not None:
            raise ValueError("Unknown step time cannot carry a value")
        timing = ResourceEvidence.unknown(Unit.SECONDS_PER_STEP, timing_source, "No matching shape timing")
    else:
        if proven in {"MEASURED_TRAINING_SOLO", "PUBLIC_PROFILE", "PUBLIC_ESTIMATED"}:
            expected = {"sku": groups[0].sku, "gpu_count": gpu.count, "global_batch": batch.global_samples,
                        "source_binding": raw["source_binding"]}
            if not raw["source_binding"] or any(profile.get(k) != v for k, v in expected.items()):
                raise ValueError("Masked or mismatched timing evidence identity")
        status = (EvidenceStatus.ESTIMATED if proven in {"SYNTHETIC_PROFILE", "PUBLIC_ESTIMATED"}
                  else EvidenceStatus.MEASURED)
        timing = ResourceEvidence(Unit.SECONDS_PER_STEP, status, timing_source, value=seconds)
    parallel = raw["parallelism"]
    offload = raw.get("offload_target", "NONE")
    plan = ExecutionPlan(work, gpu, batch, Parallelism(**parallel) if parallel is not None else None, raw["backend"],
                         raw["backend_version"], identity("sim-partition", 1, raw["groups"], raw["parallelism"]),
                         identity("sim-execution", 1, {k: v for k, v in raw.items() if k != "timing"}), raw["name"], source,
                         raw.get("zero_stage", 0), OffloadTarget(offload) if offload is not None else None,
                         raw.get("activation_checkpointing", False),
                         tuple(LinkKind(k) for k in raw.get("required_link_kinds", ())))
    placements = raw.get("allowed_placements")
    return CandidateTemplate(plan, tuple(ranks), timing,
                             _optional(raw, "network_bytes_per_second", Unit.BYTES_PER_SECOND, source),
                             frozenset(placements) if placements is not None else None,
                             _optional(raw, "parent_cpu_budget_basis_points", PARENT_UNIT, source))


def _optional(record, key, unit, source):
    return _evidence(record[key], unit, source) if key in record else None


def load(workload_path, cluster_path):
    return (parse_workload(read(workload_path), str(workload_path)),
            parse_cluster(read(cluster_path), str(cluster_path)))
