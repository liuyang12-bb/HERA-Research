"""Controlled Arena, Rubick and HERA profiles on the independent event protocol."""
from dataclasses import asdict, replace
from itertools import product
from time import perf_counter_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.rubick_fallback import FallbackConfig
from benchmark.shared_profiles import ProfileRecord, SharedProfileProvider
from experiments.hera.h2_9_2.resource_replay import RubickEpisode, instance_on
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger
from hera_sim.config import SimulationConfig
from hera_sim.scheduler_adapter import HeraSchedulerAdapter, Launch
from hera_sim.simulator import Simulator


class NativeProposalBridge:
    """The native policy proposes. The common engine alone advances work."""

    def __init__(self, episode):
        self.episode = episode
        self.ledger = episode.ledger

    def schedule(self, at, arrivals, waiting, running):
        starts, audit = self.episode.admit(at, arrivals, waiting, running)
        launches = []
        for job, allocation in starts:
            with self.ledger.read() as state:
                (lease,) = (item for item in state.leases_for(job.job_id) if item.state == "COMMITTED")
            launches.append(Launch(job.job_id, {**allocation, "nodes": [allocation["node"]],
                                               "claims": {str(c.key): c.amount for c in lease.claims}}))
        return launches, audit

    def release(self, key):
        self.episode.release(key)

    @property
    def retry_needed(self):
        return self.episode.retry_needed

    def get_metrics(self):
        return {"label": self.episode.label, **self.episode.metadata}


def scoped_view(workload, description, name):
    entries = []
    for key, plans in workload.records.items():
        (plan,) = (t for t in plans if t.plan.strategy == name)
        scope = description["workload_types"][key]["benchmark_stage"]
        query = (plan.plan.workload.model_revision, scope, plan.plan.batch.global_samples, next(iter(plan.plan.gpu.skus)), 1, 1)
        entries.append(ProfileRecord(plan, key, query, {}))
    provider = SharedProfileProvider(entries)
    return provider.view(provider.records, provider.records, f"h3.8-controlled-{name}")


def replay(view_name, manifest, workload, description, snapshot):
    before = perf_counter_ns()
    joint = view_name == "HERA-queue"
    menu = ("cpu-lean" if view_name.endswith("-lean") else "normal") if view_name.endswith(("-lean", "-normal")) else None
    config = SimulationConfig(**manifest["controlled_budget"], policy="queue-aware" if joint else "no-fragmentation",
                              joint=manifest["joint_limits"] if joint else {})
    if view_name.startswith("HERA"):
        adapter = HeraSchedulerAdapter(snapshot, workload.catalog(menu), config)
    else:
        view = scoped_view(workload, description, menu)
        fallback = FallbackConfig(6, 24, None)
        if view_name.startswith("Arena"):
            episode = ArenaAdmissionEpisode(snapshot, view, fallback_config=fallback, virtual_hardware={
                "max_mem": 6., "max_bw": None, "sm_num": None})
        else:
            episode = RubickEpisode(snapshot, {k: view.execution(k).template for k in view.allowed_execution_plan_ids},
                                    {"rubick_cpu_m_per_accounting_unit": 500, "rubick_host_bytes_per_accounting_unit": 2**29},
                                    fallback_config=fallback, profile_view=view, single_gpu_view=True,
                                    native_model_names={key: w.model_revision for key, w in workload.fingerprints.items()})
        adapter = NativeProposalBridge(episode)
    initialized = perf_counter_ns()
    result = Simulator(snapshot, workload.trace, adapter, config).run()
    result.update(mode="CONTROLLED", policy=view_name, menu=menu or "normal+cpu-lean", config=config.describe(),
                  initialize_wall_ns=initialized - before, replay_wall_ns=perf_counter_ns() - initialized)
    if result["termination"] == "COMPLETE" and result["claims_at_end"]:
        raise RuntimeError("Completed episode left ledger claims")
    return result


def theory_and_feasibility(snapshot, workload):
    """Produce a lower bound and a representative-node pair table before any episode."""
    by_kind = {}
    for entry in workload.trace:
        by_kind.setdefault(entry.kind, entry)
    node = snapshot.nodes[0]
    outcomes = []
    for left, right in product(sorted(workload.records), repeat=2):
        for p, q in product(workload.records[left], workload.records[right]):
            ledger = IndexedResourceLedger(snapshot)
            left_entry = by_kind[left].job
            right_entry = replace(by_kind[right].job, job_id=f"second-{right}")
            steps = []
            for plan, job in ((p, left_entry), (q, right_entry)):
                with ledger.read() as state:
                    instance = instance_on(state, plan, job, node)
                    if instance is None:
                        steps.append({"status": "NO_GPU_SLOT"})
                        break
                    try:
                        ledger.reserve_and_commit(instance.allocation, state.generation)
                    except AdmissionRejected as error:
                        steps.append({"status": error.report.status, "why": [asdict(r) for r in error.report.checks
                                                                             if r.status != "PASS"]})
                        break
                    steps.append({"status": "PASS"})
            if steps[0]["status"] != "PASS":
                raise ValueError("All common plans are individually executable on the frozen inventory")
            outcomes.append({"types": [left, right], "plans": [p.plan.strategy, q.plan.strategy], "checks": steps})
    jobs = workload.trace
    begin = min(j.arrival for j in jobs)
    gpu_count = sum(len(n.gpus) for n in snapshot.nodes)
    pools = sum(n.parent_cpu_budget.capacity.value for n in snapshot.nodes)
    ram = sum(n.ram_capacity.value for n in snapshot.nodes)
    refs = {}
    for menu in ("normal", "cpu-lean", "normal+cpu-lean"):
        plans = [[p for p in workload.records[j.kind] if menu == "normal+cpu-lean" or p.plan.strategy == menu] for j in jobs]
        shortest = [min(p.seconds for p in pp) * j.job.remaining_optimizer_steps for pp, j in zip(plans, jobs, strict=True)]
        bounds = {
            "release_plus_fastest": max(j.arrival - begin + d for j, d in zip(jobs, shortest, strict=True)),
            "minimum_gpu_work_over_slots": sum(shortest) / gpu_count,
            "minimum_parent_reservation_work_over_capacity": sum(
                min(p.seconds * p.parent_cpu_budget.value for p in pp) * j.job.remaining_optimizer_steps
                for pp, j in zip(plans, jobs, strict=True)) / pools,
            "minimum_ram_work_over_capacity": sum(
                min(p.seconds * p.ranks[0].ram.value for p in pp) * j.job.remaining_optimizer_steps
                for pp, j in zip(plans, jobs, strict=True)) / ram,
        }
        refs[menu] = {"lower_bound_mean_jct_s": sum(shortest) / len(shortest),
                      "lower_bound_makespan_s": max(bounds.values()), "makespan_components": bounds}
    return {"representative_node": node.node_id, "co_placement_feasibility": outcomes, "optimistic_lower_bounds": refs}
