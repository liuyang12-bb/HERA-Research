"""Bounded, isolated observation for the small shared resource replay."""
from dataclasses import asdict, dataclass
from itertools import islice
from random import Random


MODES = ("off", "sampled", "full")


@dataclass(frozen=True, slots=True)
class SampleLimits:
    seed: int
    max_jobs_per_snapshot: int
    max_plans_nodes_per_job: int
    max_records: int
    max_examined_jobs_per_snapshot: int

    def __post_init__(self):
        values = (self.max_jobs_per_snapshot, self.max_plans_nodes_per_job,
                  self.max_records, self.max_examined_jobs_per_snapshot)
        if any(type(v) is not int or v < 1 for v in values) or type(self.seed) is not int:
            raise ValueError("Sampling needs an integer seed and positive count limits")


class ReplayDiagnostics:
    def __init__(self, mode, limits):
        if mode not in MODES or (mode == "sampled" and limits is None):
            raise ValueError("Choose off, sampled with limits, or full")
        self.mode = mode
        self.limits = limits
        self.random = Random(limits.seed) if limits else None
        self.records = 0
        self.wall_ns = 0
        self.cpu_ns = 0

    def options(self, catalog, waiting, nodes):
        if self.mode == "off":
            return
        entries = waiting.items()
        if self.mode == "sampled":
            if self.records >= self.limits.max_records:
                return
            pool = list(islice(entries, self.limits.max_examined_jobs_per_snapshot))
            entries = self.random.sample(pool, min(len(pool), self.limits.max_jobs_per_snapshot))
        for key, entry in entries:
            plans = catalog.for_job(entry.job, pareto=False)
            total = len(plans) * len(nodes)
            if self.mode == "sampled":
                count = min(total, self.limits.max_plans_nodes_per_job, self.limits.max_records - self.records)
                if not count:
                    return
                indices = self.random.sample(range(total), count)
            else:
                indices = range(total)
            for index in indices:
                plan, node = divmod(index, len(nodes))
                self.records += 1
                yield key, entry, plans[plan], nodes[node]

    def add_time(self, timing):
        self.wall_ns += timing["scheduler_wall_ns"]
        self.cpu_ns += timing["scheduler_cpu_ns"]

    def describe(self):
        return {"mode": self.mode, "records": self.records,
                "sample_limits": asdict(self.limits) if self.mode == "sampled" else None}
