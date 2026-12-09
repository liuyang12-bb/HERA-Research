"""Episode-level SchedulerAdapter contract for incompatible native event loops."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

from benchmark.metrics import summarize


@dataclass
class ReplayResult:
    system: str
    mode: str
    metadata: dict
    jobs: list[dict]
    rounds: list[dict]
    metrics: dict
    allocation: dict


class SchedulerAdapter(ABC):
    system: str
    modes: tuple[str, ...]

    def __init__(self):
        self.cluster = None
        self.config = None
        self.mode = None
        self.jobs = {}
        self.result = None
        self.released = set()

    def initialize_cluster(self, cluster, config, mode):
        if self.cluster is not None:
            raise RuntimeError("Create a new adapter for each episode")
        if mode not in self.modes:
            raise ValueError(f"{self.system} does not support {mode} mode")
        cluster.homogeneous_shape(self.system)
        self.cluster, self.config, self.mode = cluster, config, mode

    def submit_job(self, job):
        if self.cluster is None or self.result is not None:
            raise RuntimeError("Jobs must be staged before scheduling")
        key = job.job_id.require(self.system, "id")
        if key in self.jobs:
            raise ValueError(f"Duplicate submission: {key}")
        job.project(self.system, self.mode)
        self.jobs[key] = job

    def schedule(self):
        if not self.jobs or self.result is not None:
            raise RuntimeError("Schedule exactly one nonempty episode per adapter")
        self.result = self._run()
        if [job["job_id"] for job in self.result.jobs] != list(self.jobs):
            raise ValueError("Result omitted, duplicated or reordered a submitted job")
        return self.result

    def release_job(self, job_id):
        """Acknowledge the native completion/release. Active cancellation is unsupported."""
        if self.result is None or job_id not in self.jobs or job_id in self.released:
            return False
        finished = any(job["job_id"] == job_id and job["completion_s"] is not None
                       for job in self.result.jobs)
        if finished and job_id not in self.result.allocation:
            self.released.add(job_id)
            return True
        return False

    def get_allocation(self):
        if self.result is None:
            raise RuntimeError("No episode allocation")
        return self.result.allocation.copy()

    def get_scheduler_metrics(self):
        if self.result is None:
            raise RuntimeError("No episode metrics")
        return self.result.metrics.copy()

    def projected(self):
        for job_id, job in self.jobs.items():
            yield job_id, job.arrival_time.require(self.system, "s"), job.project(self.system, self.mode)

    def result_from(self, metadata, jobs, rounds, allocation, gpu, timing_scope, *, cpu=None, ram=None):
        unsupported = (None, "native simulator has no corresponding capacity or reservation")
        reservations = {"gpu": gpu, "cpu": cpu or unsupported, "ram": ram or unsupported}
        metrics = summarize(self.system, jobs, rounds, reservations, timing_scope)
        return ReplayResult(self.system, self.mode, metadata, jobs, rounds, metrics, allocation)

    @abstractmethod
    def _run(self):
        """Drive the upstream simulator or HERA event loop, then collect native results."""
