"""Project matched historical solo runs with a separate, explicit reservation contract."""
import gzip
import json
from pathlib import Path
from statistics import mean, median

from benchmark.fixture import ROOT
from benchmark.shared_profiles import ProfileRecord, ProfileSource, Provenance, SharedProfileProvider
from experiments.hera.h2_5.profiles import validate
from experiments.hera.h3_3.run import read
from experiments.hera.h3_6.profiles import PLANS, ROLE, UNIT, digest, load_measurements
from hera.catalog import CandidateTemplate, RankEnvelope, certified
from hera.models import (BatchSemantics, EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration,
                         GPUGroup, Parallelism, ResourceEvidence, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import GPUDevice, NodeResources, ParentCPUBudget, ResourceSnapshot

FROZEN = Path(__file__).with_name("frozen.json")
LOCATOR = FROZEN.relative_to(ROOT).as_posix()
REPOSITORY = "liuyang12-bb/HERA-Research"
PREFETCH = {"type": "bounded ThreadPool preprocessor; one microbatch of futures",
            "microbatches": 1, "torch_dataloader_prefetch_factor": None,
            "pipeline": "CIFAR mmap; bicubic 448x448, Gaussian blur 1.25, Lanczos 32x32"}


def simulation_source():
    return EvidenceSource("H2_8_EXPLICIT_PROFILE_SIMULATION", digest(FROZEN), LOCATOR)


def distribution(values):
    return {"median": median(values), "min": min(values), "max": max(values), "n": len(values)}


def h35_pair(cfg):
    design = read(ROOT / cfg["h3_6_frozen"])
    rows, archive, checksum = load_measurements(design)
    key = cfg["profile_inputs"]["low"]
    for name, row in rows.items():
        if (row["workload"]["model"] != key["model"] or row["control"]["child_readback_bp"] != key["native_caps"][name]
                or row["workload"]["global_batch"] != cfg["global_batch"] or row["workload"]["workers"] != 2):
            raise ValueError("H3.5 solo does not match its frozen workload selector")
    result = {}
    for name, row in rows.items():
        work = row["workload"]
        result[name] = {
            "source_file": design["source_profiles"], "source_sha256": checksum, "binding": row["binding"],
            "replicates": row["replicates"], "device": row["device"], "native_cpu": row["control"],
            "dataset": row["dataset"], "runtime": row["runtime"], "input_pipeline": PREFETCH,
            "training": work, "measured_steps_per_repeat": design["optimizer_steps"],
            "step_time": row["stats"]["step_s"], "process_tree_cpu_seconds": row["stats"]["cpu_tree_seconds"],
            "mean_cpu_use": row["stats"]["cpu_seconds_per_wall_second"],
            "throttled_events": None, "throttled_seconds": None,
            "rss_peak_bytes": row["stats"]["tree_rss_peak_bytes"], "job_commit_peak_bytes": row["stats"]["job_commit_peak_bytes"],
            "pinned_total_bytes": None,
        }
    return result, [r["ratio"] for r in archive["alpha_solo"]]


def filtered_h26(cfg):
    source = ROOT / cfg["h2_6_source"]
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _signature(row):
    profile = row["profile"]
    plan = dict(profile["plan"])
    plan.pop("name")
    native = {k: v for k, v in plan["controls"].items() if k != "cpu_value"}
    device = {k: v for k, v in profile["device"].items() if k != "vram_free_bytes_before_context"}
    return (profile["workload"], profile["environment"], device, {**plan, "controls": native},
            {k: v for k, v in profile["binding"].items() if k != "plan_id"})


def h26_pair(cfg, archived, label, source_hash):
    select = cfg["profile_inputs"][label]
    sets, records = {}, {}
    design = read(ROOT / cfg["h2_6_design"])
    repeats, workers, steps = design["A"]["repeats"], design["A"]["primary_workers"], design["measured_steps"]
    locator = cfg["h2_6_source"]
    for plan_name in PLANS:
        cap = select["native_caps"][plan_name]
        picked = sorted((r for r in archived if r["experiment"] == "A" and r["condition"] == "cpu_sweep"
                         and r["trial"]["model"] == select["model"] and r["trial"]["workers"] == workers
                         and r["trial"]["quota_bp"] == cap), key=lambda r: r["trial"]["repeat"])
        if [r["trial"]["repeat"] for r in picked] != list(range(repeats)):
            raise ValueError("H2.6 coverage differs from the declared paired selector")
        sets[plan_name] = picked
        first = picked[0]["profile"]
        cpu_unit = "windows_job_cycle_basis_points"
        for row in picked:
            p = row["profile"]
            validate(p)
            if (row["source_class"] != "MEASURED_TRAINING" or p["phase"] != "SOLO"
                    or p["workload"]["model"] != select["model"] or p["plan"]["global_batch"] != cfg["global_batch"]
                    or p["metrics"]["cpu"]["quota"]["unit"] != cpu_unit
                    or p["metrics"]["cpu"]["quota"]["value"] != cap or len(p["steps"]) != steps
                    or p["binding"] != first["binding"] or _signature(row) != _signature(picked[0])):
                raise ValueError("H2.6 record failed its frozen workload/control binding")
        profiles = [r["profile"] for r in picked]
        steady = [p["metrics"]["performance"]["optimizer_step"]["value"]["mean"] for p in profiles]
        cpu = [p["metrics"]["cpu"]["time"]["value"] for p in profiles]
        def peak(key):
            return distribution([p["metrics"]["host_ram"][key]["value"] for p in profiles])
        measured = {
            "source_file": locator, "source_sha256": source_hash, "binding": first["binding"],
            "replicates": [{"run_id": p["run_id"], "repeat_id": p["repeat_id"], "seed": p["seed"]} for p in profiles],
            "device": {k: first["device"][k] for k in ("sku", "uuid", "count", "driver", "vram_capacity_bytes")},
            "native_cpu": {"requested_bp": cap, "readback_bp": cap, "unit": cpu_unit,
                           "scope": "H2.6 individual Windows Job Object; no shared parent established here",
                           "parent_readback_bp": None},
            "dataset": first["workload"]["dataset"], "runtime": first["environment"], "input_pipeline": PREFETCH,
            "training": {**first["plan"], **{k: first["workload"][k] for k in ("model", "dtype", "optimizer", "semantics")}},
            "measured_steps_per_repeat": steps, "step_time": distribution(steady),
            "process_tree_cpu_seconds": distribution(cpu),
            "mean_cpu_use": distribution([sec / (p["metrics"]["performance"]["wall"]["value"])
                                          for p, sec in zip(profiles, cpu, strict=True)]),
            "throttled_events": None, "throttled_seconds": None, "rss_peak_bytes": peak("process_tree_rss_peak"),
            "job_commit_peak_bytes": peak("job_commit_peak"), "pinned_total_bytes": None,
        }
        if any(p["metrics"]["cpu"][f]["value"] is not None for p in profiles
               for f in ("throttled_events", "throttled_time")):
            raise ValueError("Unexpected throttling data in the uninstrumented H2.6 dataset")
        records[plan_name] = measured
    ratios = []
    for n, l in zip(*(sets[p] for p in PLANS), strict=True):
        p, q = n["profile"], l["profile"]
        if (p["seed"], _signature(n)) != (q["seed"], _signature(l)) or p["binding"]["plan_id"] == q["binding"]["plan_id"]:
            raise ValueError("H2.6 comparison must match training identity and differ in the plan")
        ratios.append(mean(s["step_seconds"] for s in q["steps"]) / mean(s["step_seconds"] for s in p["steps"]))
    return records, ratios


def audit_profiles(cfg):
    archived = filtered_h26(cfg)
    hash_ = digest(ROOT / cfg["h2_6_source"])
    low = h35_pair(cfg)
    cohort = {"low": low, **{k: h26_pair(cfg, archived, k, hash_) for k in ("middle", "high")}}
    result = {}
    for key, (choices, ratios) in cohort.items():
        normal, lean = (choices[k]["step_time"]["median"] for k in PLANS)
        result[key] = {"profile_class": "MEASURED_TRAINING_SOLO", "plans": choices,
                       "alpha_cpu": lean / normal, "paired_ratios": ratios, "paired_distribution": distribution(ratios),
                       "strict_deployment_resource_bounds": None, "physical_pair_slowdown": None}
    if sorted(result, key=lambda k: result[k]["alpha_cpu"]) != ["low", "middle", "high"]:
        raise ValueError("Historical measurements do not support the frozen relative ordering")
    devices = {(r["device"]["sku"], r["device"]["uuid"], r["device"]["vram_capacity_bytes"])
               for group in result.values() for r in group["plans"].values()}
    if len(devices) != 1:
        raise ValueError("Virtual single-SKU transfer needs the same observed GPU for this phase")
    return result


def candidate_records(cfg, profiles):
    source = simulation_source()
    contract = cfg["contract"]
    records, workload = {}, {}
    for label, group in profiles.items():
        normal = group["plans"]["normal"]
        model = normal["training"]["model"]
        proof = normal["binding"]["workload_id"]
        sample = EvidenceSource("MEASURED_TRAINING", normal["source_sha256"], normal["source_file"])
        workload[label] = work = WorkloadFingerprint(model, proof, identity("h37-input", 1, normal["dataset"], proof),
                                                      "float32", normal["training"]["optimizer"],
                                                      f"h37-{cfg['profile_inputs'][label]['stage']}", sample)
        gpu = GPUConfiguration((GPUGroup(ROLE, normal["device"]["sku"], 1),), "one-node-one-gpu")
        rank = RankEnvelope(ROLE, certified(contract["cpu_millicores_per_job"], Unit.MILLICORES, source),
                            certified(contract["host_ram_bytes_per_job"], Unit.RAM_BYTES, source),
                            certified(contract["vram_bytes_per_job"], Unit.VRAM_BYTES, source))
        batch = BatchSemantics(cfg["global_batch"], normal["training"]["microbatch"], normal["training"]["accumulation"])
        records[label] = {}
        for name, row in group["plans"].items():
            binding = row["binding"]
            share = contract["parent_job_bp"][name]
            step = row["step_time"]["median"]
            timing = ResourceEvidence(Unit.SECONDS_PER_STEP, EvidenceStatus.MEASURED, sample, value=step,
                                      reason="Median of measured per-repeat solo steps; virtual transfer assumed")
            plan = ExecutionPlan(work, gpu, batch, Parallelism(1, 1, 1), "pytorch", row["runtime"]["torch"],
                                 identity("h37-single-gpu", 1, binding["gpu_configuration_id"]),
                                 identity("h37-bound-cpu-control", 1, binding["plan_id"], share), name, source)
            template = CandidateTemplate(plan, (rank,), timing, parent_cpu_budget=certified(share, UNIT, source))
            scope = f"{label} workload, one virtual same-SKU GPU, fixed global batch and profile step time"
            def provenance(kind, key, value, unit, conversion):
                local = kind == ProfileSource.SYNTHETIC_ASSUMPTION
                return Provenance(kind, REPOSITORY, source.revision if local else row["source_sha256"],
                                  LOCATOR if local else row["source_file"], key, value, unit, conversion, scope)
            fields = {
                "step_time": provenance(ProfileSource.SOURCE_MEASURED, f"{label}/{name}", step, "s/step",
                                        "repeat-median of measured solo steady mean; used unchanged at fixed 30 simulated steps"),
                "raw_binding": provenance(ProfileSource.SOURCE_MEASURED, "binding", binding, "identity", "unchanged"),
                "native_cpu": provenance(ProfileSource.SOURCE_MEASURED, "native_cpu", row["native_cpu"],
                                         row["native_cpu"]["unit"], "native request and readback"),
                "parent_reservation": provenance(ProfileSource.SYNTHETIC_ASSUMPTION, f"contract/parent_job_bp/{name}",
                                                 share, UNIT, "normal and half-size lean share, no millicores conversion"),
                "deployable_resource_bound": provenance(ProfileSource.UNKNOWN, "deployment", None, "n/a", "unverified"),
            }
            # Arena has no quota axis; same query per workload in separate static views.
            query = (model, cfg["profile_inputs"][label]["stage"], batch.global_samples, normal["device"]["sku"], 1, 1)
            records[label][name] = ProfileRecord(template, label, query, fields)
    return records, workload


def static_view(records, plan_name):
    provider = SharedProfileProvider(plans[plan_name] for plans in records.values())
    return provider.view(provider.records, provider.records, f"h3.7-{plan_name}-only")


def inventory(cfg, scene_name, device):
    contract = cfg["contract"]
    sku = device["sku"]
    scene = cfg["scenes"][scene_name]
    source = simulation_source()
    nodes = []
    for index in range(scene["nodes"]):
        node_id = f"n{index}"
        devices = tuple(GPUDevice(f"virtual-{node_id}/g{slot}", sku,
                                  certified(contract["vram_bytes_per_gpu"], Unit.VRAM_BYTES, source))
                        for slot in range(scene["gpus_per_node"]))
        pool = ParentCPUBudget(f"virtual-{node_id}/host-parent", certified(contract["parent_pool_bp"], UNIT, source))
        nodes.append(NodeResources(node_id, devices, certified(contract["cpu_millicores_per_node"], Unit.MILLICORES, source),
                                   certified(contract["host_ram_bytes_per_node"], Unit.RAM_BYTES, source), (), source,
                                   parent_cpu_budget=pool))
    return ResourceSnapshot(0, f"h3.7-{scene_name}-{source.revision}", tuple(nodes), ())
