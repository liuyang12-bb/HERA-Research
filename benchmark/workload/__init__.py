"""Schema v1 for a job envelope and source-specific training projections."""
from dataclasses import dataclass

from benchmark.evidence import Field


@dataclass(frozen=True, slots=True)
class Projection:
    model: Field
    fingerprint: Field
    batch_semantics: Field
    remaining_steps: Field
    gpu_requirement: Field
    cpu_requirement: Field
    host_ram_requirement: Field
    execution_plan: Field
    performance_evidence: Field


@dataclass(frozen=True, slots=True)
class Job:
    job_id: Field
    arrival_time: Field
    projections: dict[str, Projection]

    def project(self, system, mode):
        key = f"{system}/{mode}"
        if key not in self.projections:
            raise ValueError(f"{key} has no verified projection for {self.job_id.value}")
        self.job_id.require(system, "id")
        self.arrival_time.require(system, "s")
        return self.projections[key]
