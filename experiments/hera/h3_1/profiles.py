"""Import the pinned Arena scalar slice and label every synthetic admission bound."""
from hashlib import sha256
from math import isfinite
from pathlib import Path
import pickle

from benchmark.fixture import GIB, ROOT
from benchmark.shared_profiles import ProfileRecord, ProfileSource, Provenance, SharedProfileProvider
from experiments.hera.h2_9_2.resource_fixture import Submission
from hera.catalog import CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration,
                         GPUGroup, Job, ResourceEvidence, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot


MANIFEST = Path(__file__).with_name("profile_manifest.json").relative_to(ROOT).as_posix()
LOCAL_REPO = "liuyang12-bb/HERA-Research"
CONTRACT = EvidenceSource("H2_8_EXPLICIT_PROFILE_SIMULATION", "h3.1-resource-contract-v1", MANIFEST)


class ScalarProfiles(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected class in scalar profile data: {module}.{name}")


def scalar_database(path):
    with path.open("rb") as stream:
        return ScalarProfiles(stream).load()


def step_time(materialized, raw, key):
    if type(materialized) not in (int, float) or not isfinite(materialized) or materialized <= 0:
        raise ValueError(f"Invalid or missing timing for {key}")
    if type(raw) not in (int, float) or not isfinite(raw) or raw != materialized:
        raise ValueError(f"Conflicting raw and normalized timing for {key}")
    return float(materialized)


def import_profiles(config):
    source = config["source"]
    sku = config["cluster"]["sku"]
    db = scalar_database(ROOT / source["database"])[source["layer"]]
    local_revision = "sha256:" + sha256((ROOT / MANIFEST).read_bytes()).hexdigest()
    records = []
    works = {}
    for key, row in config["workloads"].items():
        batch = row["batch"]
        if key != f"{row['model']}_{row['version']}_{batch}":
            raise ValueError("Workload keys must bind exact model version and batch")
        raw_path = f"{source['raw_root']}/{key}.pkl"
        raw = scalar_database(ROOT / raw_path)
        workload = WorkloadFingerprint(f"{row['model']}:{row['version']}",
                                       identity("arena-opaque-workload", 1, source["commit"], key),
                                       f"{key}:global-batch-{batch}", "UNKNOWN",
                                       "OPAQUE_PUBLISHED_ARENA_ITERATION", "h3.1-simulated-iteration-v1", CONTRACT)
        works[key] = workload
        for gpus in (1, 2):
            device = f"1_{sku}_1_n_{gpus}_d"
            query = (row["model"], row["version"], batch, sku, 1, gpus)
            record_key = f"{source['layer']}/{key}/{device}"
            native_seconds = step_time(db.get(key, {}).get(device), raw.get(device), record_key)
            arena = EvidenceSource("arena", source["commit"], source["database"],
                                   (("model_key", key), ("device_key", device), ("view", source["layer"])))
            shapes = (False, True) if gpus == 1 else (False,)
            for lean in shapes:
                variant = config["model_contract"]["lean"]
                label = f"{key}/{'lean-simulated' if lean else f'published-{gpus}gpu'}"
                cpu = variant["cpu_m"] if lean else row["base_cpu_m"] + gpus * row["cpu_m_per_gpu"]
                ram_gib = variant["host_ram_gib"] if lean else row["base_ram_gib"] + gpus * row["ram_gib_per_gpu"]
                vram = row["vram_gib_per_gpu"]
                seconds = native_seconds * variant["step_multiplier"] if lean else native_seconds
                if cpu % gpus or (ram_gib * GIB) % gpus:
                    raise ValueError("Resource-model node totals must split exactly into rank envelopes")
                plan = ExecutionPlan(workload, GPUConfiguration((GPUGroup("single-node", sku, gpus),), "one-node"),
                                     BatchSemantics(batch, None, None), None, "arena-opaque-profile", source["commit"],
                                     identity("opaque-arena-shape", 1, record_key),
                                     identity("h3.1-contract", 1, cpu, ram_gib, vram, label), label, CONTRACT,
                                     zero_stage=None, offload_target=None, activation_checkpointing=None)
                rank = RankEnvelope("single-node", certified(cpu // gpus, Unit.MILLICORES, CONTRACT),
                                    certified(ram_gib * GIB // gpus, Unit.RAM_BYTES, CONTRACT),
                                    certified(vram * GIB, Unit.VRAM_BYTES, CONTRACT))
                timing = ResourceEvidence(Unit.SECONDS_PER_STEP,
                                          EvidenceStatus.ESTIMATED if lean else EvidenceStatus.EXACT,
                                          CONTRACT if lean else arena, value=seconds)
                template = CandidateTemplate(plan, (rank,), timing)
                scope = (f"{key}, fixed global batch {batch}, {sku}, one node, {gpus} GPU(s). "
                         "Scope is the declared common simulation.")
                field_key = f"workloads/{key}"
                def local(kind, key_path, raw_value, unit, conversion):
                    return Provenance(kind, LOCAL_REPO, local_revision, MANIFEST, key_path,
                                      raw_value, unit, conversion, scope)

                def published(kind, value, unit, formula, conditions=scope):
                    return Provenance(kind, source["repository"], source["commit"], source["database"],
                                      record_key, value, unit, formula, conditions)

                estimate = ProfileSource.PROJECT_MODEL_ESTIMATE
                synthetic = ProfileSource.SYNTHETIC_ASSUMPTION
                opaque = published(ProfileSource.UNKNOWN, None, "n/a", "scalar artifact carries no value")
                timing_fields = published(ProfileSource.SOURCE_REPORTED_OPTIMAL, native_seconds, "s/iteration",
                                          "one published iteration = one modeled optimizer-step counter",
                                          f"{scope} Raw matching scalar: {raw_path}; measurement command and plan unavailable.")
                fields = {
                    "model": published(ProfileSource.SOURCE_REPORTED_OPTIMAL, row["model"], "name", "decode model key"),
                    "model_version": published(ProfileSource.SOURCE_REPORTED_OPTIMAL, row["version"], "tag", "decode model key"),
                    "framework": Provenance(ProfileSource.SOURCE_REPORTED_OPTIMAL, source["repository"], source["commit"],
                                            "upstream/arena/README.md", "optimal profiling workflow", source["framework"],
                                            "workflow", "documented Alpa artifact pipeline; version unknown", scope),
                    "precision": opaque, "parallelism": opaque, "microbatch": opaque, "gradient_accumulation": opaque,
                    "offload": opaque, "checkpointing": opaque, "zero_stage": opaque,
                    "global_batch": published(ProfileSource.SOURCE_REPORTED_OPTIMAL, batch, "samples/iteration", "decode model key"),
                    "optimizer_steps": local(synthetic, "trace", "per-job trace column 3", "optimizer step",
                                             source["step_interpretation"]),
                    "gpu_sku": published(ProfileSource.SOURCE_REPORTED_OPTIMAL, sku, "sku", "decode exact device key"),
                    "gpu_layout": published(ProfileSource.SOURCE_REPORTED_OPTIMAL, (1,gpus), "nodes,gpus/node", "decode device key"),
                    "published_step_time": timing_fields,
                    "step_time_s": local(synthetic, "model_contract/lean/step_multiplier", variant["step_multiplier"],
                                         "ratio", "published_step_time × multiplier") if lean else timing_fields,
                    "cpu_m": local(synthetic if lean else estimate,
                                   "model_contract/lean/cpu_m" if lean else field_key,
                                   variant["cpu_m"] if lean else (row["base_cpu_m"], row["cpu_m_per_gpu"], gpus),
                                   "millicores", "identity" if lean else config["model_contract"]["cpu"]),
                    "host_ram_bytes": local(synthetic if lean else estimate,
                                            "model_contract/lean/host_ram_gib" if lean else field_key,
                                            variant["host_ram_gib"] if lean else (row["base_ram_gib"], row["ram_gib_per_gpu"], gpus),
                                            "GiB", "GiB × 2^30" if lean else config["model_contract"]["ram"]),
                    "vram_bytes_per_gpu": local(estimate, field_key+"/vram_gib_per_gpu", vram, "GiB", "GiB × 2^30"),
                    "numa": opaque, "pcie": opaque, "network": opaque,
                    "simulated_link_contract": local(synthetic, "cluster", (1,gpus), "nodes,gpus/node",
                                                     "one node, no link or NUMA claim in this simulation"),
                }
                records.append(ProfileRecord(template, key, None if lean else query, fields))
    return SharedProfileProvider(records), works


def inventory_and_trace(config, works, condition):
    spec = config["cluster"]
    capacity = config["capacities"][condition]
    if (spec["nodes"], spec["gpus_per_node"], spec["sku"]) != (4, 2, "v100") or len(config["trace"]) != 12:
        raise ValueError("Only the frozen four-node V100 fixture is supported")
    nodes = []
    for i in range(spec["nodes"]):
        name = f"n{i}"
        node = {**capacity, **capacity.get("node_overrides", {}).get(name, {})}
        gpus = tuple(GPUDevice(f"{name}/g{g}", spec["sku"],
                               certified(spec["vram_gib_per_gpu"] * GIB, Unit.VRAM_BYTES, CONTRACT))
                     for g in range(spec["gpus_per_node"]))
        nodes.append(NodeResources(name, gpus, certified(node["cpu_m"], Unit.MILLICORES, CONTRACT),
                                   certified(node["ram_gib"] * GIB, Unit.RAM_BYTES, CONTRACT), (), CONTRACT))
    snapshot = ResourceSnapshot(0, f"h3.1-v100-{condition}", tuple(nodes), ())
    trace = []
    for index, (at, key, work) in enumerate(config["trace"]):
        if at < (trace[-1].arrival if trace else 0) or type(work) is not int or work <= 0:
            raise ValueError("Fixed shared work requires ordered arrivals and positive optimizer-step counts")
        trace.append(Submission(at, key, Job(f"j{index:02}", works[key], work, CONTRACT)))
    return snapshot, trace
