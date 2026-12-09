"""Comparable metric names with explicit units, population and time scope."""
from math import ceil
from statistics import mean

from benchmark.evidence import Evidence, Field, unknown


def summarize(system, jobs, rounds, reservations, timing_scope):
    started = sum(job["start_s"] is not None for job in jobs)
    completed = sum(job["completion_s"] is not None for job in jobs)
    ids = {job["job_id"] for job in jobs}
    if not ids or len(ids) != len(jobs):
        raise ValueError("Each submitted job must appear once")
    for job in jobs:
        arrival, start, end = (job[x] for x in ("arrival_s", "start_s", "completion_s"))
        if (start is not None and start < arrival) or (end is not None and
                                                       (end < arrival or start is None or end < start)):
            raise ValueError(f"Invalid native timestamps for {job['job_id']}")
        job["jct_s"] = None if end is None else end - arrival
        job["waiting_s"] = None if start is None else start - arrival
    cohort = sorted(job["jct_s"] for job in jobs) if completed == len(jobs) else []
    supports = (system,)

    def simulated(value, unit, source):
        return unknown(unit, source, supports) if value is None else Field(
            value, unit, source, Evidence.SIMULATED, supports)

    def duration(value):
        return simulated(value, "s", "complete submitted set; native simulated seconds")

    result = {
        "submitted_jobs": simulated(len(jobs), "job", "submitted envelope count"),
        "started_jobs": simulated(started, "job", "first nonempty native allocations"),
        "completed_jobs": simulated(completed, "job", "native completion events"),
        "admission_rate": simulated(started / len(jobs), "ratio", "first allocation / submitted"),
        "mean_jct": duration(mean(cohort) if cohort else None),
        "mean_waiting": duration(mean(job["waiting_s"] for job in jobs) if cohort else None),
        "makespan": duration(max(job["completion_s"] for job in jobs) -
                             min(job["arrival_s"] for job in jobs) if cohort else None),
    }
    for name, fraction in (("p50_jct", .50), ("p95_jct", .95), ("p99_jct", .99)):
        result[name] = duration(cohort[ceil(fraction * len(cohort)) - 1] if cohort else None)
    for resource in ("gpu", "cpu", "ram"):
        value, source = reservations[resource]
        if value is not None and not 0 <= value <= 1 + 1e-9:
            raise ValueError(f"Over-reserved {resource}: {value}")
        result[f"{resource}_reservation"] = simulated(value, "ratio", source)
    for kind in ("wall", "cpu"):
        key = f"scheduler_{kind}_ns"
        measured = [row[key] for row in rounds
                    if key in row and row.get("timing_role", "total") == "total"]
        scope = f"{timing_scope}; " + ("elapsed wall clock" if kind == "wall" else
                                     "Python process CPU time including native in-process solver")
        result[f"scheduler_{kind}_time"] = (Field(sum(measured), "ns", scope, Evidence.MEASURED,
                                                  supports) if measured else unknown("ns", scope, supports))
    return result
