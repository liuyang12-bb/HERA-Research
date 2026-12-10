"""Controlled native strategy adapters sharing exactly one event clock and hard ledger."""
from collections import defaultdict
from dataclasses import replace
from time import perf_counter_ns, process_time_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.rubick_fallback import FallbackConfig
from benchmark.shared_profiles import ProfileRecord, SharedProfileProvider
from experiments.hera.h2_9_2.resource_replay import RubickEpisode
from hera.ledger.indexed import IndexedResourceLedger
from hera_sim.config import SimulationConfig
from hera_sim.scheduler_adapter import HeraSchedulerAdapter, Launch
from hera_sim.simulator import Simulator


def menus(workload, data):
    """Fence both baselines and HERA to one SKU per submitted type and one plan per GPU count."""
    by_sku = defaultdict(list)
    route = {}
    for key, plans in workload.records.items():
        spec = data["workload_types"][key]
        sku, = {sku for t in plans for sku in t.plan.gpu.skus}
        if sorted(t.plan.gpu.count for t in plans) != [1, 2]:
            raise ValueError("The H3.9 common menu requires uniquely identified 1/2 GPU configurations")
        route[key] = sku
        for template in plans:
            plan = template.plan
            query = (plan.workload.model_revision, spec["arena_variant"], plan.batch.global_samples, sku, 1,
                     plan.gpu.count)
            by_sku[sku].append(ProfileRecord(template, key, query, {}))
    return route, by_sku


class PartitionedNative:
    """An explicit dispatch fence for the common fixed-SKU workload."""

    def __init__(self, system, snapshot, workload, data, fallback):
        self.system = system
        self.ledger = IndexedResourceLedger(snapshot)
        self.route, records = menus(workload, data)
        self.partitions, self.owner_partition = {}, {}
        self._retry_needed = False
        for sku, rows in sorted(records.items()):
            by_sku = tuple(n for n in snapshot.nodes if all(g.sku == sku for g in n.gpus))
            scoped = replace(snapshot, nodes=by_sku)
            provider = SharedProfileProvider(rows)
            view = provider.view(provider.records, provider.records, f"h3.9-fixed-{sku}")
            if system == "arena":
                episode = ArenaAdmissionEpisode(scoped, view, fallback_config=fallback)
            else:
                episode = RubickEpisode(scoped, {k: r.template for k, r in provider.records.items()},
                                        {"rubick_cpu_m_per_accounting_unit": 500, "rubick_host_gib_per_accounting_unit": 1},
                                        fallback_config=fallback, profile_view=view,
                                        native_model_names={r.model_key: r.template.plan.workload.model_revision for r in rows},
                                        physical_node_map=tuple(n.node_id for n in by_sku))
            episode.ledger = self.ledger
            self.partitions[sku] = episode

    @property
    def retry_needed(self):
        return self._retry_needed

    def get_metrics(self):
        return {"system": self.system, "workload_sku_fence": self.route,
                "replay": "native policy per SKU; common admission; nonpreemptive",
                "native_partitions": {sku: p.metadata for sku, p in self.partitions.items()}}

    def schedule(self, at, arrivals, waiting, running):
        wall, cpu = perf_counter_ns(), process_time_ns()
        launches, records, decisions = [], {}, []
        fallback_checks = fallback_successes = 0
        self._retry_needed = False
        exhaustion, job_limits = [], []
        for sku, episode in self.partitions.items():
            pending = {key: job for key, job in waiting.items() if self.route[job.kind] == sku}
            new = tuple(j for j in arrivals if self.route[j.kind] == sku)
            active = {key: value for key, value in running.items() if self.owner_partition[key] == sku}
            if not pending:
                continue
            starts, row = episode.admit(at, new, pending, active)
            self._retry_needed |= episode.retry_needed
            for job, alloc in starts:
                self.owner_partition[job.job_id] = sku
                with self.ledger.read() as state:
                    (lease,) = (l for l in state.leases_for(job.job_id) if l.state == "COMMITTED")
                launches.append(Launch(job.job_id, {**alloc, "nodes": [alloc["node"]], "gpu_sku": sku,
                                                   "claims": {str(c.key): c.amount for c in lease.claims}}))
            records[sku] = row
            decisions.extend(row["decisions"])
            if audit := row.get("fallback"):
                fallback_checks += audit["checks"]
                fallback_successes += audit["successes"]
                if reason := audit.get("round_exhaustion"):
                    exhaustion.append(reason)
                job_limits.extend(audit.get("job_limit_hits", ()))
        return launches, {"native_by_sku": records, "decisions": decisions,
                          "fallback": {"round_exhaustion": exhaustion[0] if exhaustion else None, "job_limit_hits": job_limits,
                                       "checks": fallback_checks, "successes": fallback_successes},
                          "scheduler_wall_ns": perf_counter_ns() - wall, "scheduler_cpu_ns": process_time_ns() - cpu}

    def release(self, owner):
        self.partitions[self.owner_partition.pop(owner)].release(owner)


def replay(policy, study, workload, data, snapshot):
    queue = policy == "HERA-queue"
    overrides = {"cpu_cost": 0., "ram_cost": 0.} if policy == "HERA-host-score-off" else {}
    config = SimulationConfig(**study["simulation"], search=overrides,
                              policy="queue-aware" if queue else "no-fragmentation")
    began = perf_counter_ns()
    if policy.startswith("HERA"):
        adapter = HeraSchedulerAdapter(snapshot, workload.catalog(), config)
    else:
        system = "arena" if policy == "Arena-shared" else "rubick"
        adapter = PartitionedNative(system, snapshot, workload, data, FallbackConfig(**study["fallback"]))
    prepared = perf_counter_ns()
    result = Simulator(snapshot, workload.trace, adapter, config).run()
    result.update(mode="CONTROLLED", policy=policy, config=config.describe(),
                  initialization_wall_ns=prepared - began, execution_wall_ns=perf_counter_ns() - prepared,
                  shared_plan_ids={k: sorted(p.plan.plan_id for p in menu) for k, menu in workload.records.items()})
    return result
