"""Provenance and quantities. A recorded value alone is not a capacity certificate."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class EvidenceStatus(StrEnum):
    EXACT = "EXACT"
    MEASURED = "MEASURED"
    ESTIMATED = "ESTIMATED"
    INTERPOLATED = "INTERPOLATED"
    UNKNOWN = "UNKNOWN"
    FAILED = "FAILED"


class Unit(StrEnum):
    PARENT_CPU_BUDGET_BASIS_POINTS = "parent_cpu_budget_basis_points"
    MILLICORES = "millicores"
    LOGICAL_CPUS = "logical_cpus"
    THREADS = "threads"
    CPU_SECONDS_PER_STEP = "cpu_seconds_per_step"
    WORK_UNITS_PER_SECOND = "work_units_per_second"
    VRAM_BYTES = "gpu_vram_bytes"
    RAM_BYTES = "host_ram_bytes"
    BYTES_PER_SECOND = "bytes_per_second"
    SECONDS_PER_STEP = "seconds_per_step"
    SAMPLES_PER_SECOND = "samples_per_second"


_INTEGER_UNITS = {
    Unit.MILLICORES, Unit.LOGICAL_CPUS, Unit.THREADS, Unit.VRAM_BYTES,
    Unit.RAM_BYTES, Unit.BYTES_PER_SECOND, Unit.PARENT_CPU_BUDGET_BASIS_POINTS,
}


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    system: str
    revision: str
    locator: str
    query_key: tuple[tuple[str, str], ...] = ()
    version: int = 1

    def __post_init__(self):
        if not self.system or not self.revision or not self.locator:
            raise ValueError("Evidence requires a system, revision and locator")
        object.__setattr__(self, "query_key", tuple(tuple(pair) for pair in self.query_key))


@dataclass(frozen=True, slots=True)
class ResourceEvidence:
    """An observation scoped by its containing record and its source key.

    Certified demands use an upper bound. Certified supplies use a lower bound.
    A raw measurement does not establish either bound without explicit certification.
    """

    unit: Unit
    status: EvidenceStatus
    source: EvidenceSource
    value: int | float | None = None
    certified_lower: int | float | None = None
    certified_upper: int | float | None = None
    reason: str = ""
    version: int = 1

    def __post_init__(self):
        if not isinstance(self.unit, Unit) or not isinstance(self.status, EvidenceStatus):
            raise ValueError("Evidence requires a recognized unit and status")
        unavailable = self.status in (EvidenceStatus.UNKNOWN, EvidenceStatus.FAILED)
        if unavailable:
            if any(x is not None for x in (self.value, self.certified_lower, self.certified_upper)):
                raise ValueError("Unavailable evidence cannot carry a value or bound")
            if not self.reason:
                raise ValueError("Unavailable evidence requires a reason")
            return
        if self.value is None:
            raise ValueError("Known evidence requires a value")
        for number in (self.value, self.certified_lower, self.certified_upper):
            if number is None:
                continue
            if type(number) not in (int, float) or number < 0 or (
                isinstance(number, float) and not isfinite(number)
            ):
                raise ValueError("Evidence values and bounds must be finite and nonnegative")
            if self.unit in _INTEGER_UNITS and type(number) is not int:
                raise ValueError(f"{self.unit} requires an integer")
        if self.status not in (EvidenceStatus.EXACT, EvidenceStatus.MEASURED) and (
            self.certified_lower is not None or self.certified_upper is not None
        ):
            raise ValueError("Estimated or interpolated data cannot certify hard resources")
        if self.certified_lower is not None and self.certified_lower > self.value:
            raise ValueError("Certified lower bound exceeds the recorded value")
        if self.certified_upper is not None and self.certified_upper < self.value:
            raise ValueError("Certified upper bound is below the recorded value")

    @classmethod
    def unknown(cls, unit: Unit, source: EvidenceSource, reason: str) -> "ResourceEvidence":
        return cls(unit, EvidenceStatus.UNKNOWN, source, reason=reason)

    def demand(self, unit: Unit) -> int | None:
        value = self.certified_upper if self.unit == unit else None
        return value if type(value) is int else None

    def supply(self, unit: Unit) -> int | None:
        value = self.certified_lower if self.unit == unit else None
        return value if type(value) is int else None
