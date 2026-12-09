"""Source-scoped shared queries. A view supplies values and never ranks plans."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from hashlib import sha256
import json
from types import MappingProxyType

from hera.catalog import CandidateCatalog, CandidateTemplate
from hera.models import Unit


class ProfileSource(StrEnum):
    SOURCE_MEASURED = "SOURCE_MEASURED"
    SOURCE_MODEL_PREDICTION = "SOURCE_MODEL_PREDICTION"
    SOURCE_REPORTED_OPTIMAL = "SOURCE_REPORTED_OPTIMAL"
    PROJECT_MODEL_ESTIMATE = "PROJECT_MODEL_ESTIMATE"
    SYNTHETIC_ASSUMPTION = "SYNTHETIC_ASSUMPTION"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class Provenance:
    kind: ProfileSource
    repository: str
    revision: str
    file: str
    key: str
    raw_value: object
    raw_unit: str
    conversion: str
    conditions: str


@dataclass(frozen=True, slots=True)
class ProfileRecord:
    template: CandidateTemplate
    model_key: str
    arena_key: tuple | None
    fields: Mapping[str, Provenance]

    def __post_init__(self):
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    @property
    def plan_id(self):
        return self.template.plan.plan_id

    def archive(self):
        plan = self.template.plan
        resources = []
        for group, rank in zip(plan.gpu.groups, self.template.ranks, strict=True):
            cpu = rank.cpu.demand(Unit.MILLICORES)
            ram = rank.ram.demand(Unit.RAM_BYTES)
            resources.append({"node_role": group.role, "gpus_per_node": group.count,
                              "cpu_millicores": None if cpu is None else cpu * group.count,
                              "host_ram_bytes": None if ram is None else ram * group.count,
                              "vram_bytes_per_gpu": rank.vram.demand(Unit.VRAM_BYTES)})
        return {"plan_id": self.plan_id, "configuration_fingerprint": self.template.fingerprint,
                "workload_id": plan.workload.key, "model_key": self.model_key, "label": plan.strategy,
                "gpu_count": plan.gpu.count, "global_batch": plan.batch.global_samples,
                "step_time_s": self.template.seconds, "arena_query_key": self.arena_key,
                "resolved_node_requests": resources,
                "fields": {key: asdict(value) for key, value in self.fields.items()}}


class SharedProfileProvider:
    def __init__(self, records):
        records = tuple(records)
        by_id = {record.plan_id: record for record in records}
        queries = [record for record in records if record.arena_key is not None]
        by_query = {record.arena_key: record.plan_id for record in queries}
        if len(by_id) != len(records) or len(by_query) != len(queries):
            raise ValueError("Duplicate or conflicting shared profile selectors")
        if not records or any(record.template.seconds is None for record in records):
            raise ValueError("Shared executable profiles need finite positive timing evidence")
        self.records = MappingProxyType(by_id)
        self.arena_queries = MappingProxyType(by_query)

    def view(self, execution, prediction, version):
        return ProfileView(self, frozenset(execution), frozenset(prediction), version)


@dataclass(frozen=True, slots=True)
class ProfileView:
    provider: SharedProfileProvider
    allowed_execution_plan_ids: frozenset[str]
    allowed_prediction_plan_ids: frozenset[str]
    version: str
    profile_view_hash: str = field(init=False)

    def __post_init__(self):
        if (not self.version or not self.allowed_execution_plan_ids
                or not self.allowed_execution_plan_ids <= self.allowed_prediction_plan_ids
                or not self.allowed_prediction_plan_ids <= self.provider.records.keys()):
            raise ValueError("Invalid shared profile view fence")
        payload = self.describe()
        payload["profiles"] = [self.provider.records[key].archive() for key in sorted(self.allowed_prediction_plan_ids)]
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "profile_view_hash", sha256(data.encode("utf-8")).hexdigest())

    def describe(self):
        result = {"profile_view_version": self.version,
                  "allowed_execution_plan_ids": sorted(self.allowed_execution_plan_ids),
                  "allowed_prediction_plan_ids": sorted(self.allowed_prediction_plan_ids)}
        if hasattr(self, "profile_view_hash"):
            result["profile_view_hash"] = self.profile_view_hash
        return result

    def execution(self, key):
        if key not in self.allowed_execution_plan_ids:
            raise KeyError(f"Execution plan outside the allowed view: {key}")
        return self.provider.records[key]

    def prediction(self, key):
        if key not in self.allowed_prediction_plan_ids:
            raise KeyError(f"Performance plan outside the allowed view: {key}")
        return self.provider.records[key]

    def arena_lookup(self, key):
        found = self.provider.arena_queries.get(key)
        if found is None:
            raise KeyError(f"Unknown Arena profile selector: {key}")
        return self.prediction(found)

    def catalog(self):
        return CandidateCatalog(tuple(self.execution(key).template for key in sorted(self.allowed_execution_plan_ids)))

    def rubick_offers(self):
        rows = {}
        for key in sorted(self.allowed_execution_plan_ids):
            record = self.execution(key)
            if record.arena_key is None:
                raise ValueError("Rubick's current slice requires one profiled shape per GPU count")
            batch, gpus = record.template.plan.batch.global_samples, record.template.plan.gpu.count
            batch_and_rows = rows.setdefault(record.model_key, (batch, {}))
            if batch_and_rows[0] != batch or gpus in batch_and_rows[1]:
                raise ValueError("Ambiguous Rubick workload or GPU bin")
            batch_and_rows[1][gpus] = {"id": key, "step_s": self.prediction(key).template.seconds}
        return rows
