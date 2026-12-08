"""Canonical, source-separated profile records. No range here is an admission certificate."""

from datetime import datetime, timezone
from hashlib import sha256
from math import ceil
from statistics import mean, median

from hera.models.workload import identity


FORMAT_VERSION = 1
SOURCE_TYPES = {"MEASURED_TRAINING": "MEASURED", "PUBLIC_PROFILE": "PUBLISHED", "SYNTHETIC_FIXTURE": "SIMULATED"}


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def metric(value, unit, scope, method, *, source_type="MEASURED_TRAINING", reason=None):
    return {"status": SOURCE_TYPES[source_type] if value is not None else "UNKNOWN",
            "value": value, "unit": unit, "scope": scope, "method": method,
            "reason": None if value is not None else reason or "Collector does not expose this measurement"}


def identified(kind, payload):
    return {**payload, "id": identity(f"h2.4-{kind}", FORMAT_VERSION, payload)}


def validate_profile(row):
    """Validate semantic references, in addition to the supplied JSON Schema."""
    source_type = row["source_class"]
    expected_values = SOURCE_TYPES[source_type]
    if row["schema_version"] != FORMAT_VERSION or row["evidence_source"]["source_class"] != source_type:
        raise ValueError("Profile schema or source class mismatch")
    nodes = {key: row[key] for key in ("workload", "gpu_configuration", "execution_plan", "placement")}
    if source_type == "MEASURED_TRAINING" and any(entry is None for entry in nodes.values()):
        raise ValueError("Measured training requires a complete identity binding")
    for key, entry in nodes.items():
        if entry is not None and identified(key, {k: v for k, v in entry.items() if k != "id"}) != entry:
            raise ValueError(f"Invalid {key} identity")
    workload, gpu, plan, placement = (nodes[name] for name in ("workload", "gpu_configuration", "execution_plan", "placement"))
    def record_id(item):
        return item["id"] if item is not None else None

    expected_binding = {"workload_id": record_id(workload), "plan_id": record_id(plan), "placement_id": record_id(placement)}
    if row["binding"] != expected_binding:
        raise ValueError("Missing or mismatched workload, plan or placement binding")
    if plan:
        if plan["workload_id"] != record_id(workload) or plan["gpu_configuration_id"] != record_id(gpu):
            raise ValueError("Cross-record workload or GPU configuration mismatch")
        if plan["global_batch"] != plan["microbatch"] * plan["accumulation_steps"] or min(
            plan["global_batch"], plan["microbatch"], plan["accumulation_steps"]
        ) < 1:
            raise ValueError("Batch semantics do not match single-device execution")
    if placement and (placement["gpu_configuration_id"] != record_id(gpu)
                      or gpu["count"] != len(placement["device_keys"])):
        raise ValueError("Cross-record device binding mismatch")
    for category in ("cpu_requirement", "host_memory_requirement", "gpu_observation", "performance_prediction"):
        for value in row[category].values():
            if value["status"] == "UNKNOWN":
                if value["value"] is not None or not value["reason"]:
                    raise ValueError("UNKNOWN quantities require a null value and a reason")
            elif value["status"] != expected_values or value["value"] is None or value["reason"] is not None:
                raise ValueError("Measurement source class and value disagree")
    return row


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    return {"n": len(ordered), "mean": mean(ordered), "p50": median(ordered),
            "p95": ordered[ceil(.95 * len(ordered)) - 1], "min": ordered[0], "max": ordered[-1]}


def hardware_key(gpu_uuid):
    return "sha256:" + sha256(("HERA H2.4 device\n" + gpu_uuid).encode()).hexdigest()
