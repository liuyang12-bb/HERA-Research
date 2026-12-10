"""Full-cohort scheduling metrics and time-integrated resource reservations."""
from collections import Counter
from math import ceil, isclose
from statistics import mean
import sys

from hera.resources import ResourceKind

GPU = ResourceKind.GPU_SLOT
CPU = ResourceKind.CPU
RAM = ResourceKind.HOST_RAM
PARENT = ResourceKind.PARENT_CPU_BUDGET


def tracked(k):
    return (k.kind in (GPU, PARENT) or (k.kind in (CPU, RAM) and k.domain_id is None))


class ReservationMeter:
    def __init__(self, snapshot):
        self.limits = {k: v for k, v in snapshot.capacity_limits().items() if tracked(k)}
        self.used, self.integrated, self.capacities = Counter(), Counter(), Counter()
        self.uncertified = {k.kind for k, v in self.limits.items() if v is None}
        for key, amount in self.limits.items():
            if amount is not None:
                self.capacities[key.kind] += amount
        self.last = 0.
        self.series = [{"at_s": 0., **self.used_view()}]

    def advance(self, at):
        for kind in (GPU, CPU, RAM, PARENT):
            self.integrated[kind] += self.used[kind] * (at - self.last)
        self.last = at

    def change(self, lease, direction, at):
        self.advance(at)
        for claim in lease.claims:
            if tracked(claim.key):
                self.used[claim.key.kind] += direction * claim.amount
        if any(n < 0 or n > self.capacities[k] for k, n in self.used.items()):
            raise RuntimeError("Reservation meter diverged from lease capacities")
        row = {"at_s": at, **self.used_view()}
        if self.series[-1]["at_s"] == at:
            self.series[-1] = row
        else:
            self.series.append(row)

    def used_view(self):
        return {kind.value: self.used[kind] for kind in (GPU, CPU, RAM, PARENT)}

    def ratios(self):
        return {kind.value: (self.integrated[kind] / (self.capacities[kind] * self.last)
                             if kind not in self.uncertified and self.last and self.capacities[kind] else None)
                for kind in (GPU, CPU, RAM, PARENT)}

    def reconcile(self, snapshot):
        actual = Counter()
        for key, amount in snapshot.usage().items():
            if tracked(key):
                actual[key.kind] += amount
        if actual != self.used:
            raise RuntimeError("End-of-run occupancy differs from the ledger")


def peak_process_memory():
    """Process-lifetime resident high water, including the Python runtime."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_wset", "wset", "quota_peak_paged", "quota_paged",
                                                    "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")
            ]

        kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        counters = Counters(cb=ctypes.sizeof(Counters))
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return counters.peak_wset
        return None
    try:
        import resource
    except ImportError:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def summarize(jobs, rounds, meter):
    completed = [j for j in jobs if j["finish_s"] is not None]
    if any(not isclose(j["jct_s"], j["wait_s"] + j["execution_s"], rel_tol=1e-10, abs_tol=1e-9) for j in completed):
        raise RuntimeError("Job timings violate JCT = waiting + execution")
    complete = len(completed) == len(jobs)
    values = sorted(j["jct_s"] for j in completed) if complete else []

    def average(key):
        return mean(j[key] for j in completed) if complete else None

    ratios = meter.ratios()
    return {
        "submitted_jobs": len(jobs), "completed_jobs": len(completed), "incomplete_jobs": len(jobs) - len(completed),
        "admission_rate": sum(j["start_s"] is not None for j in jobs) / len(jobs),
        "mean_jct_s": average("jct_s"), "mean_wait_s": average("wait_s"), "mean_execution_s": average("execution_s"),
        "p50_jct_s": values[ceil(len(values) * .50) - 1] if values else None,
        "p95_jct_s": values[ceil(len(values) * .95) - 1] if values else None,
        "makespan_s": max(j["finish_s"] for j in completed) - min(j["arrival_s"] for j in jobs) if complete else None,
        "gpu_reservation_utilization": ratios[GPU], "cpu_reservation_utilization": ratios[CPU],
        "ram_reservation_utilization": ratios[RAM], "parent_cpu_budget_utilization": ratios[PARENT],
        "scheduler_wall_ns": sum(r.get("scheduler_wall_ns", 0) for r in rounds),
        "scheduler_cpu_ns": sum(r.get("scheduler_cpu_ns", 0) for r in rounds),
        "search_evaluations": sum(r.get("round_evaluated", 0) for r in rounds)
                              if any("round_evaluated" in r for r in rounds) else None,
        "budget_exhaustion_rounds": sum(bool(r.get("round_exhaustion") or r.get("fallback", {}).get("round_exhaustion")
                                             or r.get("fallback", {}).get("job_limit_hits")
                                             or r.get("joint", {}).get("reason", "").endswith(("_TIME", "_EVALUATIONS", "_LIMIT"))
                                             or any(set(d.get("limits", ())) & {"JOB_TIME", "ROUND_TIME", "JOB_EVALUATIONS",
                                                                               "ROUND_EVALUATIONS"}
                                                    for d in r.get("decisions", ()))) for r in rounds),
        "scheduling_rounds": len(rounds), "peak_simulator_memory_bytes": peak_process_memory(),
        "peak_simulator_memory_scope": "process-lifetime peak resident memory including interpreter and adapter imports",
    }
