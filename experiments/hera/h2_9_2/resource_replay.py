"""Joint CPU-only execution with one hard gate and two independent proposal paths."""
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import groupby
from math import floor

from adapters.budget import search_settings
from adapters.observations import measured
from adapters.rubick import RubickPolicy, add_padding, feedback, job_info, projected_matrix
from benchmark.fixture import GIB
from benchmark.metrics import summarize
from experiments.hera.h2_8.fixture import probes
from experiments.hera.h2_9_2.resource_fixture import build
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKind
from hera.scheduler.scalable import ScalableScheduler
from hera.search.placement import PlacementTemplate

RESOURCES = (ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM)
RUBICK_LABEL = "Rubick-artifact + shared admission"


def instance_on(state, template, job, node):
    group, = template.plan.gpu.groups
    cards = tuple(card for card in node.gpus if state.gpu_owner(card.gpu_id) is None)
    if len(cards) < group.count:
        return None
    physical = PlacementTemplate(((group.role, node.node_id, cards[:group.count]),), ())
    return template.bind(job, physical.bind(template, state), state)


def reservation(candidate, lease):
    allocation = candidate.allocation
    where, = allocation.placement.nodes
    return {"plan": candidate.template.plan.strategy, "plan_id": lease.plan_id,
            "placement_id": lease.placement_id, "node": where.node_id,
            "native_node": int(where.node_id[1:]), "gpu_ids": [rank.gpu_id for rank in where.ranks],
            "gpu_count": len(where.ranks), "cpu_m": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.CPU),
            "host_ram_bytes": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.HOST_RAM),
            "vram_bytes": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.VRAM),
            "step_s": candidate.iteration_seconds}


@dataclass(frozen=True)
class Active:
    start: float
    end: float
    job: object
    allocation: dict

    def attained(self, at):
        return min(self.job.remaining_optimizer_steps,
                   floor((at - self.start) / self.allocation["step_s"]))


class HeraEpisode:
    label = "HERA H2.8 ScalableScheduler"

    def __init__(self, snapshot, catalog, works, spec):
        mode = spec.get("budget_mode", "bounded")
        settings = search_settings(mode)
        pool = probes(snapshot, catalog, settings, limit_per_plan=8, job_types=works.values())
        self.scheduler = ScalableScheduler(snapshot, catalog, pool, settings)
        self.ledger = self.scheduler.ledger
        self.metadata = {"budget_mode": mode, "search_settings": asdict(settings),
                         "timing_scope": {"total": "ScalableScheduler.schedule",
                                          "phases": "native per-search audit inside scheduler, never added"},
                         "demand_pool": sorted(works), "demand_pool_source": "one fixed probe per catalog workload"}

    def admit(self, at, arrivals, waiting, running):
        if arrivals:
            self.scheduler.queue.submit_batch(at, ((entry.job, 0) for entry in arrivals))
        self.scheduler.queue.wake_retries()
        starts, row = self.scheduler.schedule(at)
        if set(self.scheduler.queue.pending_ids) != set(waiting) - {entry.job.job_id for entry, _, _ in starts}:
            raise RuntimeError("The HERA queue lost or duplicated a pending job")
        return [(entry.job, reservation(candidate, lease)) for entry, candidate, lease in starts], row

    def release(self, key):
        self.scheduler.release(key)

    @property
    def retry_needed(self):
        return self.scheduler.queue.retry_ready or self.scheduler.queue.ready()


class RubickEpisode:
    label = RUBICK_LABEL

    def __init__(self, snapshot, templates, spec):
        self.official = RubickPolicy()
        self.ledger = IndexedResourceLedger(snapshot)
        self.templates = templates
        self.batch = spec["batch"]
        self.cpu_unit = spec["rubick_cpu_m_per_accounting_unit"]
        self.ram_unit = spec["rubick_host_gib_per_accounting_unit"] * GIB
        self.offers = {kind: {row["gpu"]: row for row in family["plans"]
                             if row["id"] in family["rubick_visible_offer"]}
                       for kind, family in spec["workloads"].items()}
        self.matrices = {kind: projected_matrix(offers, self.batch) for kind, offers in self.offers.items()}
        module = self.official.job_module
        self.nodes = add_padding(module, {
            index: module.NodeInfo({"gpu": len(node.gpus),
                                    "cpu": node.cpu_capacity.value // self.cpu_unit,
                                    "mem": node.ram_capacity.value // self.ram_unit,
                                    "intra_bandwidth": 0, "inter_bandwidth": 0}, False)
            for index, node in enumerate(snapshot.nodes)
        })
        if any(node.cpu_capacity.value % self.cpu_unit or node.ram_capacity.value % self.ram_unit
               for node in snapshot.nodes):
            raise ValueError("Rubick input capacity conversion would round")
        self.arrived = {}
        self.metadata = {"cpu_millicores_per_accounting_unit": self.cpu_unit,
                         "host_bytes_per_accounting_unit": self.ram_unit,
                         "thread_index_used_by_policy": 1,
                         "timing_scope": {"total": "official optimize plus common placement validation and admission",
                                          "phases": "official optimize is a nested interval"},
                         "plan_projection": {k: {g: row["id"] for g, row in offers.items()}
                                             for k, offers in self.offers.items()},
                         "running_resize_or_preemption": "UNSUPPORTED_IN_COMMON_EXECUTION"}

    def admit(self, at, arrivals, waiting, running):
        self.arrived.update((entry.job.job_id, entry) for entry in arrivals)
        active = {key: entry for key, entry in self.arrived.items() if key in waiting or key in running}
        starts_and_audit, clocks = measured(self._admit, at, active, running)
        starts, trace = starts_and_audit
        return starts, {"at": at, **clocks, **trace}

    def _admit(self, at, active, running):
        jobs = {}
        for key, entry in active.items():
            job = running.get(key)
            steps = job.attained(at) if job else 0
            jobs[key] = job_info(self.official.job_module, entry.kind, self.matrices[entry.kind],
                                 self.matrices[entry.kind][1][1][0][0], age=at-entry.arrival,
                                 batch=self.batch, steps=steps,
                                 throughput=self.batch / job.allocation["step_s"] if job else 0)
            jobs[key].remaining_optimizer_steps = entry.job.remaining_optimizer_steps - steps
        accepted = {key: job.allocation for key, job in running.items()}
        previous = feedback(accepted, self.cpu_unit, self.ram_unit)
        self.official.reconcile(active, accepted)
        proposal, call = self.official.optimize(jobs, self.nodes, previous)
        for key, row in call["input_jobs"].items():
            row["remaining_optimizer_steps"] = jobs[key].remaining_optimizer_steps
        starts, decisions = [], []
        proposals = list(dict.fromkeys((*proposal["gpu"], *active)))
        for key in proposals:
            entry = active[key]
            nodes = proposal["gpu"].get(key, [])
            plan = proposal["exec_plan"].get(key, ())
            decision = {"job": key, "offered_nodes": nodes, "offered_plan": plan}
            if key in running:
                preserved = nodes == previous["gpu"][key] and plan == previous["exec_plan"][key]
                decision["status"] = "PRESERVED" if preserved else "RUNNING_CHANGE_UNSUPPORTED"
            elif not nodes:
                decision["status"] = "POLICY_NO_OFFER"
            elif len(set(nodes)) != 1 or nodes[0] not in range(4) or len(plan) != 1:
                raise ValueError("Unsupported shape proposed by Rubick common projection")
            else:
                template = self.templates[plan[0]]
                if len(nodes) != template.plan.gpu.count or template.plan.workload != entry.job.workload:
                    raise ValueError("Rubick proposal disagrees with its exact plan binding")
                with self.ledger.read() as state:
                    node = state.resource_maps[0][f"n{nodes[0]}"]
                    candidate = instance_on(state, template, entry.job, node)
                    if candidate is None:
                        decision["status"] = "REJECTED_GPU_SLOTS"
                    else:
                        try:
                            lease = self.ledger.reserve_and_commit(candidate.allocation, candidate.generation)
                        except AdmissionRejected as error:
                            decision.update(status="REJECTED_HARD_GATE", checks=[asdict(check) for check in
                                            error.report.checks if check.status != "PASS"])
                        else:
                            row = reservation(candidate, lease)
                            accepted[key] = row
                            starts.append((entry.job, row))
                            decision.update(status="STARTED", allocation=row)
            decisions.append(decision)
        statuses = self.official.reconcile(active, accepted)
        return starts, {"decisions": decisions, "official_call": {"timing_role": "subphase", **call},
                        "next_previous": feedback(accepted, self.cpu_unit, self.ram_unit),
                        "status_after_admission": statuses}

    def release(self, key):
        self.ledger.release(key)

    retry_needed = False


def probe_pending(ledger, catalog, waiting):
    """Untimed same-gate witnesses, independent of both policies' choices."""
    diagnostics = []
    with ledger.read() as state:
        for key, entry in waiting.items():
            for template in catalog.for_job(entry.job, pareto=False):
                for node in state.nodes:
                    candidate = instance_on(state, template, entry.job, node)
                    record = {"job": key, "plan": template.plan.strategy, "node": node.node_id}
                    if candidate is None:
                        record.update(status="FAIL", failed_resources=["GPU_SLOT"])
                    else:
                        report = JointPlacementOptimizer.evaluate(candidate.allocation, state)
                        record.update(status=report.status,
                                      failed_resources=sorted({check.subject.split("/", 1)[0] for check in report.checks
                                                               if check.status == "FAIL"}))
                    diagnostics.append(record)
    return diagnostics


def run(spec, condition, policy):
    snapshot, catalog, templates, works, trace = build(spec, condition)
    if policy == "hera":
        engine = HeraEpisode(snapshot, catalog, works, spec)
    elif policy == "rubick":
        engine = RubickEpisode(snapshot, templates, spec)
    else:
        raise ValueError(f"Unknown common resource policy: {policy}")
    by_time = {at: list(entries) for at, entries in groupby(trace, key=lambda entry: entry.arrival)}
    waiting, active = {}, {}
    jrows = {entry.job.job_id: {"job_id": entry.job.job_id, "arrival_s": entry.arrival,
                               "workload": entry.kind, "optimizer_steps": entry.job.remaining_optimizer_steps,
                               "start_s": None, "completion_s": None, "post_start_pause_s": None,
                               "allocation": None}
             for entry in trace}
    now = 0
    integrated = Counter()
    capacities = Counter()
    rounds = []
    for key, amount in snapshot.capacity_limits().items():
        if key.kind in RESOURCES and (key.kind == ResourceKind.GPU_SLOT or key.domain_id is None):
            capacities[key.kind] += amount

    retries = 0
    while by_time or active or (waiting and engine.retry_needed and retries < 3):
        candidates = list(by_time) + [job.end for job in active.values()]
        if waiting and engine.retry_needed and retries < 3:
            candidates.append(now + 1)
        tick = min(candidates)
        if tick > spec["horizon_s"]:
            break
        inventory = engine.ledger.snapshot()
        for key, value in inventory.usage().items():
            if key.kind in RESOURCES and (key.kind == ResourceKind.GPU_SLOT or key.domain_id is None):
                integrated[key.kind] += (tick - now) * value
        now = tick
        finished = [key for key, job in active.items() if job.end <= now]
        for key in finished:
            engine.release(key)
            del active[key]
            jrows[key].update(completion_s=now, post_start_pause_s=0.0)
        arrivals = by_time.pop(tick, [])
        waiting.update((entry.job.job_id, entry) for entry in arrivals)
        if waiting or (active and policy == "rubick"):
            before = probe_pending(engine.ledger, catalog, waiting)
            starts, row = engine.admit(now, arrivals, waiting, active)
            for job, allocation in starts:
                key = job.job_id
                del waiting[key]
                end = now + job.remaining_optimizer_steps * allocation["step_s"]
                active[key] = Active(now, end, job, allocation)
                jrows[key].update(start_s=now, allocation=allocation)
            row.update(arrivals=[entry.job.job_id for entry in arrivals], completions=finished,
                       waiting_after=list(waiting), running_after=sorted(active),
                       candidate_witnesses_before=before,
                       candidate_witnesses_after=probe_pending(engine.ledger, catalog, waiting))
            rounds.append(row)
        else:
            starts = ()
            rounds.append({"at": now, "arrivals": [], "completions": finished,
                           "waiting_after": [], "running_after": sorted(active)})
        engine.ledger.validate()
        retries = 0 if starts or arrivals or finished else retries + 1

    end_state = engine.ledger.snapshot()
    jobs = list(jrows.values())
    live = {lease.owner_id for lease in end_state.allocations if lease.state.active}
    if live != set(active):
        raise RuntimeError("Ledger active owners differ from the executor")
    unscheduled = [key for key, row in jrows.items() if row["completion_s"] is None]
    ratios = {kind: integrated[kind] / (capacities[kind] * now) if now else None for kind in RESOURCES}
    scopes = ("gpu", "cpu", "ram")
    reservations = {name: (ratios[kind], f"shared ledger {kind} integral / capacity-time")
                    for name, kind in zip(scopes, RESOURCES, strict=True)}
    metrics = summarize(policy, jobs, rounds, reservations,
                        "HERA native scheduling" if policy == "hera" else "Rubick official policy + shared admission")
    return {"policy": engine.label, "condition": condition, "data_class": "SYNTHETIC_FIXTURE",
            "metadata": engine.metadata, "jobs": jobs, "rounds": rounds,
            "metrics": {key: asdict(metric) for key, metric in metrics.items()},
            "raw_reservation_integrals": {str(kind): integrated[kind] for kind in RESOURCES},
            "integral_observation_end_s": now,
            "scheduler_candidate_evaluations": (sum(row.get("round_evaluated", 0) for row in rounds)
                                                if policy == "hera" else None),
            "termination": "COMPLETE" if not unscheduled else "INCOMPLETE",
            "uncompleted_jobs": unscheduled, "never_submitted_before_stop": sorted(
                entry.job.job_id for entries in by_time.values() for entry in entries),
            "waiting_at_end": list(waiting), "active_leases_at_end": sorted(live),
            "claims_at_end": {str(key): value for key, value in end_state.usage().items()}}
