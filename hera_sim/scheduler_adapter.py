"""Translate HERA queue and lease records into simulator launch decisions."""
from dataclasses import dataclass

from hera.resources import ResourceKind
from hera.scheduler.scalable import ScalableScheduler


@dataclass(frozen=True, slots=True)
class Launch:
    job_id: str
    allocation: dict


def from_lease(candidate, lease):
    plan = candidate.template.plan
    nodes = candidate.allocation.placement.nodes
    claims = lease.claims

    def sum_of(kind):
        return sum(c.amount for c in claims if c.key.kind == kind
                   and (kind in (ResourceKind.VRAM, ResourceKind.PARENT_CPU_BUDGET) or c.key.domain_id is None))

    return {
        "plan": plan.strategy, "plan_id": plan.plan_id, "placement_id": lease.placement_id,
        "workload_id": plan.workload.key, "global_batch": plan.batch.global_samples,
        "gpu_sku": next(iter(plan.gpu.skus)), "gpu_count": plan.gpu.count,
        "gpu_ids": [r.gpu_id for n in nodes for r in n.ranks], "nodes": [n.node_id for n in nodes],
        "ranks": [{"node": n.node_id, "gpu_id": r.gpu_id, "rank": r.rank, "numa_id": r.numa_id}
                  for n in nodes for r in n.ranks],
        "cpu_m": sum_of(ResourceKind.CPU), "host_ram_bytes": sum_of(ResourceKind.HOST_RAM),
        "vram_bytes": sum_of(ResourceKind.VRAM), "step_s": candidate.iteration_seconds,
        "timing_source": candidate.template.iteration.source.system,
        "parent_cpu_budget_basis_points": sum_of(ResourceKind.PARENT_CPU_BUDGET),
        "claims": {str(c.key): c.amount for c in claims},
    }


class HeraSchedulerAdapter:
    """Simulation-facing API. Candidate scoring remains in ScalableScheduler."""

    def __init__(self, cluster, catalog, config):
        self.scheduler = ScalableScheduler(cluster, catalog, (), config.settings(), policy=config.policy,
                                           retain_candidate_outcomes=False,
                                           **({"joint_limits": config.joint} if config.joint else {}))
        self.ledger = self.scheduler.ledger
        self.started = {}
        self.completed = set()

    @property
    def retry_needed(self):
        return self.scheduler.queue.retry_ready or self.scheduler.queue.ready()

    def submit(self, at, arrivals):
        self.scheduler.queue.submit_batch(at, ((entry.job, entry.priority) for entry in arrivals))

    def schedule(self, at, arrivals, waiting, running):
        self.submit(at, arrivals)
        self.scheduler.queue.wake_retries()
        starts, audit = self.scheduler.schedule(at)
        launches = [Launch(entry.job.job_id, from_lease(candidate, lease)) for entry, candidate, lease in starts]
        self.started.update((launch.job_id, launch.allocation) for launch in launches)
        if len(self.scheduler.queue) != len(waiting) - len(launches):
            raise RuntimeError("Simulator and scheduler disagree about the waiting job count")
        return launches, audit

    def release(self, owner):
        self.scheduler.release(owner)
        self.completed.add(owner)

    def get_status(self, owner):
        if owner in self.completed:
            return "COMPLETED"
        if owner in self.started:
            return "RUNNING"
        if owner in self.scheduler.queue.iter_pending_ids():
            return "WAITING"
        return "UNKNOWN"

    def get_metrics(self):
        return {"policy": self.scheduler.policy, "ledger_generation": self.ledger.snapshot().generation}
