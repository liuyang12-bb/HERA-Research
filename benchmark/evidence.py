"""Shared field metadata. Missing and unsupported values are explicit."""
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

SYSTEMS = ("arena", "sia", "gavel", "hera")


class Evidence(StrEnum):
    SYNTHETIC_FIXTURE = "SYNTHETIC_FIXTURE"
    PUBLIC_PROFILE = "PUBLIC_PROFILE"
    SIMULATED = "SIMULATED"
    MEASURED = "MEASURED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class Field:
    value: object
    unit: str
    source: str
    evidence_status: Evidence
    supported_systems: tuple[str, ...] = SYSTEMS

    def __post_init__(self):
        object.__setattr__(self, "supported_systems", tuple(self.supported_systems))
        if not self.unit or not self.source:
            raise ValueError("Field requires a unit and source")
        if not set(self.supported_systems) <= {*SYSTEMS, "rubick", "fifo"}:
            raise ValueError("Invalid system in field support")
        if (self.evidence_status == Evidence.UNKNOWN) != (self.value is None):
            raise ValueError("UNKNOWN must be represented with null")
        if isinstance(self.value, float) and not isfinite(self.value):
            raise ValueError("Non-finite field value")

    def require(self, system, unit):
        if self.unit != unit or self.value is None or system not in self.supported_systems:
            raise ValueError(f"{system} cannot use the {self.unit} value from {self.source}")
        return self.value


def unknown(unit, reason, supported_systems=()):
    return Field(None, unit, reason, Evidence.UNKNOWN, supported_systems)
