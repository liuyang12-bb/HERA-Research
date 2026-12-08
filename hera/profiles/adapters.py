"""Read pinned audit CSVs as independent, read-only evidence catalogs."""

from collections import defaultdict
import csv
from dataclasses import dataclass, replace
from hashlib import sha256
from io import StringIO
from math import isfinite, isclose
from pathlib import Path

from hera.models import EvidenceSource, EvidenceStatus, PerformancePrediction, ResourceEvidence, Unit


@dataclass(frozen=True, slots=True)
class CandidateProfile:
    """An observed profile projection, without a HERA execution identity."""

    model: str
    gpu_sku: str | None
    gpu_count: int | None
    node_count: int | None
    placement: str | None
    gpus_per_node: int | None
    raw_plan: str | None
    parallelism: tuple[int, int, int] | None
    parallelism_kind: str | None
    batch_samples: int | None
    batch_kind: str | None
    source: EvidenceSource
    record_status: EvidenceStatus
    prediction: PerformancePrediction
    cpu_threads_per_gpu: ResourceEvidence
    cpu_requirement: ResourceEvidence
    host_ram_requirement: ResourceEvidence
    bandwidth_requirement: ResourceEvidence
    ambiguous_latency: bool = False
    version: int = 1


class _Catalog:
    def __init__(self, repository: str | Path):
        path = Path(repository) / self.path
        data = path.read_bytes()
        if sha256(data).hexdigest() != self.digest:
            raise ValueError(f"Audit CSV does not match the published digest: {self.path}")
        profiles = []
        groups = defaultdict(list)
        for line, row in enumerate(csv.DictReader(StringIO(data.decode("utf-8-sig"))), start=2):
            parsed = self._parse(row, line)
            if parsed is not None:
                key, profile = parsed
                groups[key].append(len(profiles))
                profiles.append(profile)
        for indices in groups.values():
            latencies = {profiles[i].prediction.iteration_time.value for i in indices} - {None}
            if len(latencies) > 1:
                for i in indices:
                    profiles[i] = replace(profiles[i], ambiguous_latency=True)
        self._profiles = tuple(profiles)

    def query(
        self, model: str, *, gpu_sku: str | None = None, gpu_count: int | None = None,
        placement: str | None = None, raw_plan: str | None = None,
        parallelism: tuple[int, int, int] | None = None, batch_samples: int | None = None,
        node_count: int | None = None, cpu_threads_per_gpu: int | None = None,
    ) -> tuple[CandidateProfile, ...]:
        """Match supplied filters exactly. Omitted filters return the records as archived."""
        return tuple(profile for profile in self._profiles
                     if profile.model == model
                     and (gpu_sku is None or profile.gpu_sku == gpu_sku)
                     and (gpu_count is None or profile.gpu_count == gpu_count)
                     and (placement is None or profile.placement == placement)
                     and (raw_plan is None or profile.raw_plan == raw_plan)
                     and (parallelism is None or profile.parallelism == parallelism)
                     and (batch_samples is None or profile.batch_samples == batch_samples)
                     and (node_count is None or profile.node_count == node_count)
                     and (cpu_threads_per_gpu is None or profile.cpu_threads_per_gpu.value == cpu_threads_per_gpu))

    def records(self) -> tuple[CandidateProfile, ...]:
        return self._profiles


def _quantity(value, unit, status, source, reason):
    if value is None:
        terminal = EvidenceStatus.FAILED if status == EvidenceStatus.FAILED else EvidenceStatus.UNKNOWN
        return ResourceEvidence(unit, terminal, source, reason=reason)
    return ResourceEvidence(unit, status, source, value=value)


def _optional_int(value):
    return int(value) if value else None


class ArenaProfileAdapter(_Catalog):
    path = "research/audit/arena/phase_a0_2/AP_PROFILE_COVERAGE.csv"
    digest = "bc251f0dfa470aee45f65c642f89edca07361bbd92b82f0f7614f800a1f9f5ea"
    revision = "87b09e9109158e351803a940ef089b75d581485a"
    model_version = "HERA Arena A0.2/de9aef2"
    _status = {"EXACT": EvidenceStatus.EXACT, "ESTIMATED": EvidenceStatus.ESTIMATED,
               "MISSING": EvidenceStatus.UNKNOWN, "FAILED": EvidenceStatus.FAILED}

    def _parse(self, row, line):
        origin = row["source"]
        status = self._status[row["status"]]
        source = EvidenceSource("arena", self.revision, f"{self.path}:{line}", tuple(
            (name, row[name]) for name in ("source", "model_key", "device_key", "pp", "dp", "mp",
                                          "row_index", "sentinel", "reason")
        ))
        batch = int(row["batch_size"])
        plan = tuple(int(row[field]) for field in ("pp", "dp", "mp")) if row["pp"] else None
        seconds = None
        speed = None
        if status in (EvidenceStatus.EXACT, EvidenceStatus.ESTIMATED):
            seconds = float(row["iteration_s"])
            speed = float(row["samples_per_s"])
            if not isfinite(seconds) or seconds <= 0 or not isclose(speed, batch / seconds, rel_tol=1e-12):
                raise ValueError(f"Inconsistent valid Arena timing at audit row {line}")
        value_status = EvidenceStatus.MEASURED if seconds is not None and origin == "ground_truth" else status
        prediction = PerformancePrediction(
            self.model_version,
            _quantity(seconds, Unit.SECONDS_PER_STEP, value_status, source, row["reason"]),
            _quantity(speed, Unit.SAMPLES_PER_SECOND, value_status, source, row["reason"]),
        )
        host_reason = "Arena's public performance row has no plan-bound host or link requirement"
        profile = CandidateProfile(
            row["model_key"], row["gpu_type"], int(row["gpu_count"]), int(row["nodes"]),
            row["device_key"], int(row["gpus_per_node"]), None, plan,
            "ARENA_PP_DP_MP" if plan else None, batch, "GLOBAL_SAMPLES_PER_ITERATION",
            source, status, prediction,
            ResourceEvidence.unknown(Unit.THREADS, source, host_reason),
            ResourceEvidence.unknown(Unit.MILLICORES, source, host_reason),
            ResourceEvidence.unknown(Unit.RAM_BYTES, source, host_reason),
            ResourceEvidence.unknown(Unit.BYTES_PER_SECOND, source, host_reason),
        )
        return (origin, row["model_key"], row["device_key"], plan), profile


class RubickProfileAdapter(_Catalog):
    path = "research/audit/rubick/PROFILE_COVERAGE.csv"
    digest = "d5d6b59e5ce335eb32eb6c6508af887c6241e2a53b0144ccf2ae6963c9e04993"
    revision = "80e85248c65c1ae231e2cf8bbfe0918b7af45c98"
    model_version = "HERA Rubick R0/8c60678"

    def _parse(self, row, line):
        if row["evidence_kind"] == "WORKLOAD_REQUEST":
            return None
        if row["status"] not in ("POSITIVE", "INVALID"):
            raise ValueError(f"Unknown Rubick profile status at audit row {line}")
        source = EvidenceSource("rubick", self.revision, f"{self.path}:{line}", tuple(
            (name, row[name]) for name in ("source", "source_line", "evidence_kind", "model", "gpu_sku",
                                          "placement", "gpus", "cpu_threads_per_gpu", "plan",
                                          "raw_strategy_flags", "zero_type", "global_or_profile_batch")
        ))
        status = EvidenceStatus.MEASURED if row["status"] == "POSITIVE" else EvidenceStatus.FAILED
        seconds = None
        if status == EvidenceStatus.MEASURED:
            seconds = float(row["iter_time_s"]) if row["iter_time_s"] else float(row["iter_time_ms"]) / 1000
            if not isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Inconsistent valid Rubick timing at audit row {line}")
        threads = _optional_int(row["cpu_threads_per_gpu"])
        thread_evidence = _quantity(threads, Unit.THREADS, EvidenceStatus.EXACT,
                                    source, "Profile does not identify CPU threads")
        prediction = PerformancePrediction(
            self.model_version,
            _quantity(seconds, Unit.SECONDS_PER_STEP, status, source, "Published iteration time is invalid"),
            ResourceEvidence.unknown(Unit.SAMPLES_PER_SECOND, source,
                                     "Profile does not specify verified global optimizer-step samples"),
        )
        batch = _optional_int(row["global_or_profile_batch"])
        profile = CandidateProfile(
            row["model"], row["gpu_sku"] or None, _optional_int(row["gpus"]), _optional_int(row["nodes"]),
            row["placement"] or None, None, row["plan"], None, None,
            batch, "PROFILE_INPUT_BATCH" if batch is not None else None, source, status, prediction, thread_evidence,
            ResourceEvidence.unknown(Unit.MILLICORES, source, "Configured threads do not certify CPU quota"),
            ResourceEvidence.unknown(Unit.RAM_BYTES, source, "Published profile lacks per-plan host RAM"),
            ResourceEvidence.unknown(Unit.BYTES_PER_SECOND, source, "Published profile lacks a link reservation bound"),
        )
        return (row["source"], row["model"], row["placement"], row["gpus"], threads,
                row["plan"], batch, row["raw_strategy_flags"]), profile
