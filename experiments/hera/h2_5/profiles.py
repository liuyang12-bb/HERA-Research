"""Canonical H2.5 profiles and exact HERA identity reconstruction."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import ceil, isclose, isfinite
from statistics import mean, median
from uuid import UUID

from hera.models import (
    BatchSemantics, EvidenceSource, ExecutionPlan, GPUConfiguration, GPUGroup, NodePlacement,
    Parallelism, PlacedNode, RankPlacement, WorkloadFingerprint,
)
from hera.models.workload import identity


SCHEMA_VERSION = 1
COLLECTOR = "HERA_H2.5_PYTORCH"
METRICS = {
    "gpu": {
        "vram_allocated_peak": "bytes", "vram_reserved_peak": "bytes", "busy": "percent",
        "training_stream": "seconds_per_optimizer_step", "h2d_stream": "seconds_per_optimizer_step",
        "allocator_limit": "bytes",
    },
    "cpu": {
        "quota": ("windows_job_cycle_basis_points", "millicores"), "time": "cpu_seconds",
        "sampled_peak": "cpu_cores", "throttled_events": "events", "throttled_time": "seconds",
        "dataloader_workers": "workers",
    },
    "host_ram": {
        "trainer_rss_peak": "bytes", "process_tree_rss_peak": "bytes", "job_commit_peak": "bytes",
        "numa": "bytes", "pinned_input_microbatch_peak": "bytes", "pinned_total": "bytes",
        "memory_limit": "bytes", "cohost_commit_peak": "bytes", "cohost_memory_limit": "bytes",
    },
    "performance": {
        "warmup": "seconds", "optimizer_step": "seconds_per_optimizer_step", "wall": "seconds",
        "parameter_delta_l2": "l2",
    },
}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def stat(values):
    data = sorted(values)
    if not data:
        return None
    return {"n": len(data), "mean": mean(data), "p50": median(data),
            "p95": data[ceil(.95 * len(data))-1], "min": data[0], "max": data[-1]}


def metric(value, unit, scope, method, reason=None):
    return {"status": "MEASURED" if value is not None else "UNKNOWN", "value": value, "unit": unit,
            "scope": scope, "method": method, "reason": None if value is not None else reason or "Unavailable"}


def _canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class Binding:
    workload: WorkloadFingerprint
    plan: ExecutionPlan
    placement: NodePlacement

    def keys(self):
        return {"workload_id": self.workload.key, "plan_id": self.plan.plan_id,
                "gpu_configuration_id": self.plan.gpu.configuration_id, "placement_id": self.placement.placement_id}


def source_for(row, locator="H2.5 measured training"):
    return EvidenceSource(COLLECTOR, row["evidence"]["collector_sha256"], locator, (
        ("run_id", row["run_id"]), ("repeat_id", row["repeat_id"]),
        ("phase", row["phase"]), ("data_class", row["data_class"]),
    ))


def bind(row, source=None):
    origin = source or source_for(row)
    w, d, x, e = (row[name] for name in ("workload", "device", "plan", "environment"))
    affinity = e["cpu_affinity"]
    if (d["count"] != 1 or not d["uuid"].startswith("GPU-") or
            str(UUID(d["uuid"][4:])) != d["uuid"][4:].lower()):
        raise ValueError("Exactly one NVIDIA physical GPU UUID is required")
    if not isinstance(affinity, list) or not affinity or sorted(set(affinity)) != affinity:
        raise ValueError("A known, unique CPU affinity set is required for these exact profiles")
    workload = WorkloadFingerprint(
        w["model"], identity("h2.5-model-graph", 1, w["model"], w["workloads_sha256"], e["torch"], e["torchvision"]),
        _canonical({"dataset": w["dataset"], "batch": x["global_batch"], "sample_order": w["sample_order"]}),
        w["dtype"], w["optimizer"], w["semantics"], origin,
    )
    gpu = GPUConfiguration((GPUGroup("trainer", d["sku"], 1),), "single-cuda-device")
    controls = x["controls"]
    execution = ExecutionPlan(
        workload, gpu, BatchSemantics(x["global_batch"], x["microbatch"], x["accumulation"]),
        Parallelism(1, 1, 1), "pytorch-cuda", e["torch"],
        identity("h2.5-partition", 1, "single-device", w["model"]),
        identity("h2.5-runtime", 1, _canonical({**x, "controls": controls}), e["cuda"],
                 e["cudnn"], e["torchvision"], e["numpy"], e["psutil"], row["evidence"]["collector_sha256"]),
        x["name"], origin,
    )
    host = e["host_label"]
    topology = identity("h2.5-placement-envelope", 1, host, d["uuid"], d["sku"], d["vram_capacity_bytes"],
                        d["driver"], d["driver_model"], affinity, e["os"], e["os_version"],
                        row["phase"], e["cohost"])
    placement = NodePlacement((PlacedNode("trainer", host, (RankPlacement(0, d["uuid"]),)),),
                              host, (), topology, origin)
    return Binding(workload, execution, placement)


def _positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _validate_metric(value, units):
    valid_units = (units,) if isinstance(units, str) else units
    if value["unit"] not in valid_units or not value["scope"] or not value["method"]:
        raise ValueError("Metric unit, scope or method is invalid")
    if value["status"] == "UNKNOWN":
        if value["value"] is not None or not value["reason"]:
            raise ValueError("UNKNOWN metric must be null with a reason")
        return
    if value["status"] != "MEASURED" or value["reason"] is not None:
        raise ValueError("Profile metrics must be MEASURED or UNKNOWN")
    observed = value["value"]
    if isinstance(observed, dict):
        if not observed:
            raise ValueError("Empty measured mapping")
        for field in observed.values():
            if isinstance(field, dict):
                for item in field.values():
                    if type(item) not in (int, float) or not isfinite(item) or item < 0:
                        raise ValueError("Invalid numeric value in measured detail")
            elif type(field) not in (int, float) or not isfinite(field) or field < 0:
                raise ValueError("Invalid numeric value in measured summary")
    elif type(observed) not in (int, float) or not isfinite(observed) or observed < 0:
        raise ValueError("Measured quantity must be finite and nonnegative")


def validate(row, source=None):
    if row["schema_version"] != SCHEMA_VERSION or row["data_class"] != "MEASURED_TRAINING":
        raise ValueError("Only H2.5 MEASURED_TRAINING is accepted")
    if row["evidence"]["collector"] != COLLECTOR or row["phase"] not in ("SMOKE", "SOLO", "CONCURRENT"):
        raise ValueError("Unsupported collector or phase")
    if (type(row["repeat_index"]) is not int or row["repeat_index"] < 0 or not row["run_id"]
            or row["repeat_id"] != identity("h2.5-repeat", 1, row["run_id"], row["repeat_index"], row["seed"])):
        raise ValueError("Invalid repeat identity")
    result = bind(row, source)
    if row["binding"] != result.keys():
        raise ValueError("Workload/Plan/GPU/Placement identity mismatch")
    if row["phase"] == "CONCURRENT" and not row["environment"]["cohost"]:
        raise ValueError("Concurrent context must be bound")
    metrics = row["metrics"]
    for name, entries in METRICS.items():
        if set(metrics[name]) != set(entries):
            raise ValueError(f"Missing or unexpected {name} measurements")
        for key, unit in entries.items():
            _validate_metric(metrics[name][key], unit)
    for key, field in (("optimizer_step", "step_seconds"), ("parameter_delta_l2", None)):
        selected = metrics["performance"][key]["value"]
        if field is None:
            if not _positive(selected):
                raise ValueError("Successful training must change model parameters")
        elif (not row["steps"] or not all(_positive(item[field]) for item in row["steps"])
              or selected != stat([item[field] for item in row["steps"]])):
            raise ValueError("Invalid step data or summary")
    controls = row["plan"]["controls"]
    quota, memory = metrics["cpu"]["quota"], metrics["host_ram"]["memory_limit"]
    if quota["value"] != controls["cpu_value"] or quota["unit"] != controls["cpu_unit"]:
        raise ValueError("CPU quota observation does not match plan")
    if memory["value"] != controls["memory_limit_bytes"] or metrics["cpu"]["dataloader_workers"]["value"] != row["plan"]["workers"]:
        raise ValueError("Host limit or worker observation does not match plan")
    device_limit = metrics["gpu"]["allocator_limit"]["value"]
    if device_limit is not None and device_limit != row["plan"]["allocator_limit_bytes"]:
        raise ValueError("GPU allocator observation does not match plan")
    if not isclose(metrics["performance"]["wall"]["value"],
                   (row["steady_end_unix_ns"]-row["steady_start_unix_ns"])/1e9, rel_tol=.02, abs_tol=.01):
        raise ValueError("Wall and Unix timestamps disagree")
    return result
