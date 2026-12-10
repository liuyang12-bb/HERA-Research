"""Joint CPU-only execution with one hard gate and two independent proposal paths."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import groupby, islice
from math import floor, isfinite
from time import perf_counter_ns, process_time_ns

from adapters.budget import search_settings
from adapters.observations import measured
from adapters.rubick import RubickPolicy, add_padding, feedback, job_info, projected_matrix
from adapters.rubick_fallback import feasible_fallback
from benchmark.fixture import GIB
from benchmark.metrics import summarize
from benchmark.replay_diagnostics import ReplayDiagnostics
from experiments.hera.h2_8.fixture import probes
from experiments.hera.h2_9_2.resource_fixture import build
from hera.catalog import CandidateCatalog
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger, ResourceStateSummary
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKind
from hera.scheduler.scalable import LIGHTWEIGHT_POLICIES, ScalableScheduler
from hera.search.placement import PlacementTemplate

RESOURCES = (ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM)
POOL = ResourceKind.PARENT_CPU_BUDGET
RESERVATION_FIELDS = dict(zip(RESOURCES, ("gpu_count", "cpu_m", "host_ram_bytes"), strict=True)) | {
    POOL: "parent_cpu_budget_basis_points",
}
RUBICK_LABEL = "Rubick-artifact + shared admission"
FALLBACK_LABEL = "Rubick-artifact + bounded feasible fallback"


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
    result = {"plan": candidate.template.plan.strategy, "plan_id": lease.plan_id,
            "placement_id": lease.placement_id, "node": where.node_id,
            "native_node": int(where.node_id[1:]), "gpu_ids": [rank.gpu_id for rank in where.ranks],
            "gpu_count": len(where.ranks), "cpu_m": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.CPU),
            "host_ram_bytes": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.HOST_RAM),
            "vram_bytes": sum(c.amount for c in lease.claims if c.key.kind == ResourceKind.VRAM),
            "step_s": candidate.iteration_seconds}
    for claim in lease.claims:
        if claim.key.kind == POOL:
            result.update(parent_cpu_budget_basis_points=claim.amount, parent_cpu_budget_domain=claim.key.domain_id)
    return result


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

    def __init__(self, snapshot, catalog, works, spec, *, probe_catalog=None, settings_overrides=None,
                 decision_sample=None, completion_limits=None, retain_candidate_outcomes=True,
                 policy=None, changed_prediction_limit=0):
        mode = spec.get("budget_mode", "bounded")
        settings = replace(search_settings(mode), **(settings_overrides or {}))
        lightweight = policy in LIGHTWEIGHT_POLICIES
        pool = () if lightweight else probes(snapshot, probe_catalog or catalog, settings,
                                              limit_per_plan=8, job_types=works.values())
        self.scheduler = ScalableScheduler(snapshot, catalog, pool, settings, decision_sample=decision_sample,
                                           completion_limits=completion_limits, policy=policy,
                                           changed_prediction_limit=changed_prediction_limit,
                                           retain_candidate_outcomes=retain_candidate_outcomes)
        settings = self.scheduler.config
        completion = self.scheduler.completion
        self.ledger = self.scheduler.ledger
        self.metadata = {"budget_mode": mode, "search_settings": asdict(settings),
                         "objective": "completion_time" if completion else self.scheduler.policy,
                         "policy_mode": self.scheduler.policy,
                         "completion_limits": asdict(completion.limits) if completion else None,
                         "completion_fallback": completion.fallback_status if completion else None,
                         "shadow_deduplicated": completion.deduplicate if completion else False,
                         "timing_scope": {"total": "ScalableScheduler.schedule",
                                          "phases": "native per-search audit inside scheduler, never added"},
                         "demand_pool": [] if lightweight else sorted(works),
                         "demand_pool_source": "disabled by policy" if lightweight else "one fixed probe per full catalog workload",
                         "demand_probe_coverage_gaps": self.scheduler.demands.coverage,
                         "demand_probe_signatures": len(self.scheduler.demands.signatures),
                         "demand_probe_initial": asdict(self.scheduler.demands.observe())}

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

    def __init__(self, snapshot, templates, spec, *, fallback_config=None, profile_view=None, single_gpu_view=False,
                 native_model_names=None, physical_node_map=None):
        self.official = RubickPolicy()
        self.single_gpu_view = single_gpu_view
        self.fallback_config = fallback_config
        self._fallback_checked = {}
        self.retry_needed = False
        self.label = FALLBACK_LABEL if fallback_config else RUBICK_LABEL
        self.node_ids = tuple(range(len(snapshot.nodes)))
        self.physical_node_map = tuple(physical_node_map) if physical_node_map is not None else None
        if self.physical_node_map is not None and self.physical_node_map != tuple(n.node_id for n in snapshot.nodes):
            raise ValueError("Rubick node mapping must follow the native inventory order")
        self.ledger = IndexedResourceLedger(snapshot)
        self.templates = templates
        self.plan_key = "plan_id" if profile_view else "plan"
        self.cpu_unit = spec["rubick_cpu_m_per_accounting_unit"]
        self.ram_unit = spec["rubick_host_bytes_per_accounting_unit"] if "rubick_host_bytes_per_accounting_unit" in spec else (
            spec["rubick_host_gib_per_accounting_unit"] * GIB)
        if type(self.ram_unit) is not int or self.ram_unit <= 0:
            raise ValueError("Rubick Host accounting requires positive integral bytes per unit")
        if profile_view is None:
            projections = {kind: (spec["batch"], {row["gpu"]: row for row in family["plans"]
                                                   if row["id"] in family["rubick_visible_offer"]})
                           for kind, family in spec["workloads"].items()}
        else:
            projections = profile_view.rubick_offers()
        self.offers = {kind: offers for kind, (_, offers) in projections.items()}
        self.batches = {kind: batch for kind, (batch, _) in projections.items()}
        if native_model_names is not None and native_model_names.keys() != self.offers.keys():
            raise ValueError("Rubick native model names must cover every projected workload identity")
        self.native_model_names = native_model_names
        self.matrices = {kind: projected_matrix(offers, self.batches[kind], single_gpu_view=single_gpu_view)
                         for kind, offers in self.offers.items()}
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
        if self.physical_node_map is not None:
            self.metadata["physical_node_by_native_index"] = dict(enumerate(self.physical_node_map))
        if native_model_names is not None:
            self.metadata["native_model_names"] = dict(native_model_names)
        if profile_view:
            self.metadata.update(profile_view.describe())
            plateau = "2..8" if self.single_gpu_view else "3..8"
            self.metadata["solver_only_indices"] = {"-1": "infeasible sentinel", "0": "no allocation",
                                                   plateau: "slope probes alias the largest executable shape"}
        if fallback_config:
            self.metadata["fallback_settings"] = asdict(fallback_config)
            self.metadata["timing_scope"]["fallback"] = "nested fixed-order checks after all native proposals"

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
            batch = self.batches[entry.kind]
            model = entry.kind if self.native_model_names is None else self.native_model_names[entry.kind]
            jobs[key] = job_info(self.official.job_module, model, self.matrices[entry.kind],
                                 self.matrices[entry.kind][1][1][0][0], age=at-entry.arrival,
                                 batch=batch, steps=steps,
                                 throughput=batch / job.allocation["step_s"] if job else 0)
            jobs[key].remaining_optimizer_steps = entry.job.remaining_optimizer_steps - steps
        accepted = {key: job.allocation for key, job in running.items()}
        previous = feedback(accepted, self.cpu_unit, self.ram_unit, plan_key=self.plan_key)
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
            elif self.single_gpu_view and (len(nodes) != 1 or nodes[0] not in self.node_ids
                                           or plan != (self.offers[entry.kind][1]["id"],)):
                decision["status"] = "REJECTED_OUTSIDE_SINGLE_GPU_VIEW"
            elif len(set(nodes)) != 1 or nodes[0] not in self.node_ids or len(plan) != 1:
                raise ValueError("Unsupported shape proposed by Rubick common projection")
            else:
                outcome, allocation = self._attempt(entry, plan[0], nodes[0], gpu_count=len(nodes))
                decision.update(outcome)
                if allocation is not None:
                    accepted[key] = allocation
                    starts.append((entry.job, allocation))
            decisions.append(decision)
        fallback = {}
        if self.fallback_config:
            fallback_decisions = [
                {**d, "offered_nodes": [], "offered_plan": ()}
                if d["status"] == "REJECTED_OUTSIDE_SINGLE_GPU_VIEW" else d for d in decisions
            ] if self.single_gpu_view else decisions
            (extra, details), clocks = measured(feasible_fallback, self.fallback_config, fallback_decisions, active,
                                                accepted, self.offers, self.node_ids, self._attempt,
                                                checked=self._fallback_checked)
            self.retry_needed = details["retry_needed"]
            starts.extend(extra)
            fallback["fallback"] = {"timing_role": "subphase", **clocks, **details}
        statuses = self.official.reconcile(active, accepted)
        return starts, {"decisions": decisions, "official_call": {"timing_role": "subphase", **call},
                        "next_previous": feedback(accepted, self.cpu_unit, self.ram_unit, plan_key=self.plan_key),
                        "status_after_admission": statuses, **fallback}

    def _attempt(self, entry, plan, node_id, *, gpu_count=None):
        template = self.templates[plan]
        if ((gpu_count is not None and gpu_count != template.plan.gpu.count)
                or template.plan.workload != entry.job.workload):
            raise ValueError("Rubick proposal disagrees with its exact plan binding")
        with self.ledger.read() as state:
            physical = self.physical_node_map[node_id] if self.physical_node_map is not None else f"n{node_id}"
            node = state.resource_maps[0][physical]
            candidate = instance_on(state, template, entry.job, node)
            if candidate is None:
                return {"status": "REJECTED_GPU_SLOTS"}, None
            try:
                lease = self.ledger.reserve_and_commit(candidate.allocation, candidate.generation)
            except AdmissionRejected as error:
                return {"status": "REJECTED_HARD_GATE",
                        "checks": [asdict(check) for check in error.report.checks if check.status != "PASS"]}, None
            row = reservation(candidate, lease)
            row["native_node"] = node_id
            return {"status": "STARTED", "allocation": row}, row

    def release(self, key):
        self.ledger.release(key)
        self.arrived.pop(key)
        self._fallback_checked.clear()


def probe_pending(ledger, catalog, waiting, diagnostics):
    """Optional same-gate observations outside either policy's scheduling clock."""
    records = []
    with ledger.read() as state:
        for key, entry, template, node in diagnostics.options(catalog, waiting, state.nodes):
            candidate = instance_on(state, template, entry.job, node)
            record = {"job": key, "plan": template.plan.strategy, "node": node.node_id}
            if candidate is None:
                record.update(status="FAIL", failed_resources=["GPU_SLOT"])
            else:
                report = JointPlacementOptimizer.evaluate(candidate.allocation, state)
                record.update(status=report.status,
                              failed_resources=sorted({check.subject.split("/", 1)[0] for check in report.checks
                                                       if check.status == "FAIL"}))
            records.append(record)
    return records


def change_occupancy(occupied, capacities, allocation, direction):
    for kind in capacities:
        occupied[kind] += direction * allocation.get(RESERVATION_FIELDS[kind], 0)
        if not 0 <= occupied[kind] <= capacities[kind]:
            raise RuntimeError(f"Invalid executor occupancy for {kind}")


def _h292_episode(spec, condition, policy, fallback_config, menu):
    snapshot, catalog, templates, works, trace = build(spec, condition)
    if menu != "full" and (menu != "fast-wide" or policy != "hera"):
        raise ValueError("The candidate menu control applies only to HERA")
    if (policy == "rubick-fallback") != (fallback_config is not None):
        raise ValueError("The Rubick fallback comparison requires explicit limits")
    if policy == "hera":
        forecast_catalog = catalog
        if menu == "fast-wide":
            visible = {plan for family in spec["workloads"].values() for plan in family["rubick_visible_offer"]}
            catalog = CandidateCatalog(tuple(template for name, template in templates.items() if name in visible))
        engine = HeraEpisode(snapshot, catalog, works, spec, probe_catalog=forecast_catalog)
        engine.metadata["candidate_menu"] = menu
    elif policy in ("rubick", "rubick-fallback"):
        engine = RubickEpisode(snapshot, templates, spec, fallback_config=fallback_config)
    else:
        raise ValueError(f"Unknown common resource policy: {policy}")
    return snapshot, catalog, trace, engine


def run(spec, condition, policy, *, diagnostics="off", sample_limits=None, fallback_config=None, menu="full"):
    def prepare():
        return _h292_episode(spec, condition, policy, fallback_config, menu)

    return run_prepared(spec, condition, policy, prepare, diagnostics=diagnostics, sample_limits=sample_limits)


def round_population(waiting, active, mode, limit):
    if mode == "full":
        return {"waiting_after": list(waiting), "running_after": sorted(active)}
    return {"waiting_count_after": len(waiting), "running_count_after": len(active),
            "waiting_sample_after": list(islice(waiting, limit)), "running_sample_after": list(islice(active, limit))}


def run_prepared(spec, condition, policy, prepare, *, diagnostics="off", sample_limits=None,
                 round_log="full", round_sample_limit=8):
    """Run the same event order, atomic gate and time model for prepared adapters."""
    if round_log not in ("bounded", "full") or type(round_sample_limit) is not int or not 0 <= round_sample_limit <= 8:
        raise ValueError("Round logging requires bounded/full and a sample limit of 0 to 8")
    wall_started, cpu_started = perf_counter_ns(), process_time_ns()
    observer = ReplayDiagnostics(diagnostics, sample_limits)
    snapshot, catalog, trace, engine = prepare()
    executor_init_wall = perf_counter_ns() - wall_started
    executor_init_cpu = process_time_ns() - cpu_started
    by_time = {at: list(entries) for at, entries in groupby(trace, key=lambda entry: entry.arrival)}
    waiting, active = {}, {}
    jrows = {entry.job.job_id: {"job_id": entry.job.job_id, "arrival_s": entry.arrival,
                               "workload": entry.kind, "optimizer_steps": entry.job.remaining_optimizer_steps,
                               "start_s": None, "completion_s": None, "post_start_pause_s": None,
                               "allocation": None}
             for entry in trace}
    now = 0
    integrated = Counter()
    occupied = Counter()
    capacities = Counter()
    rounds = []
    round_log_wall_ns = round_log_cpu_ns = 0
    limits = snapshot.capacity_limits()
    tracks_parent = any(key.kind == POOL for key in limits)
    resources = (*RESOURCES, POOL) if tracks_parent else RESOURCES
    tracked_keys = {key for key in limits if key.kind in resources
                    and (key.kind in (ResourceKind.GPU_SLOT, POOL) or key.domain_id is None)}
    for key in tracked_keys:
        if limits[key] is not None:
            capacities[key.kind] += limits[key]

    retries = 0
    retry_events = []
    max_retries, retry_delay = spec.get("max_idle_retries", 3), spec.get("retry_delay_s", 1)
    if type(max_retries) is not int or max_retries < 0 or not isfinite(retry_delay) or retry_delay <= 0:
        raise ValueError("The shared executor needs a finite nonnegative retry count and positive delay")
    stopped = "NO_FUTURE_EVENT"
    while by_time or active or (waiting and engine.retry_needed and retries < max_retries):
        candidates = list(by_time) + [job.end for job in active.values()]
        retry_at = now + retry_delay if waiting and engine.retry_needed and retries < max_retries else None
        if retry_at is not None:
            candidates.append(retry_at)
        tick = min(candidates)
        if tick > spec["horizon_s"]:
            stopped = "HORIZON_LIMIT"
            break
        if tick == retry_at:
            retry_events.append(tick)
        for kind in resources:
            integrated[kind] += (tick - now) * occupied[kind]
        now = tick
        finished = [key for key, job in active.items() if job.end <= now]
        for key in finished:
            engine.release(key)
            change_occupancy(occupied, capacities, active.pop(key).allocation, -1)
            jrows[key].update(completion_s=now, post_start_pause_s=0.0)
        arrivals = by_time.pop(tick, [])
        waiting.update((entry.job.job_id, entry) for entry in arrivals)
        if waiting or (active and policy in ("rubick", "rubick-fallback")):
            observations = {}
            if diagnostics != "off":
                before, clocks = measured(probe_pending, engine.ledger, catalog, waiting, observer)
                observer.add_time(clocks)
                observations["candidate_witnesses_before"] = before
            starts, row = engine.admit(now, arrivals, waiting, active)
            for job, allocation in starts:
                key = job.job_id
                del waiting[key]
                end = now + job.remaining_optimizer_steps * allocation["step_s"]
                active[key] = Active(now, end, job, allocation)
                change_occupancy(occupied, capacities, allocation, 1)
                jrows[key].update(start_s=now, allocation=allocation)
            if diagnostics != "off":
                after, clocks = measured(probe_pending, engine.ledger, catalog, waiting, observer)
                observer.add_time(clocks)
                observations["candidate_witnesses_after"] = after
            row.update(arrivals=[entry.job.job_id for entry in arrivals], completions=finished, **observations)
        else:
            starts = ()
            row = {"at": now, "arrivals": [], "completions": finished}
        wall_snapshot, cpu_snapshot = perf_counter_ns(), process_time_ns()
        row.update(round_population(waiting, active, round_log, round_sample_limit))
        round_log_wall_ns += perf_counter_ns() - wall_snapshot
        round_log_cpu_ns += process_time_ns() - cpu_snapshot
        rounds.append(row)
        if diagnostics == "full":
            _, clocks = measured(engine.ledger.validate)
            observer.add_time(clocks)
        retries = 0 if starts or arrivals or finished else retries + 1

    engine.ledger.validate()
    end_state = engine.ledger.snapshot()
    audited = Counter()
    for key, amount in end_state.usage().items():
        if key in tracked_keys:
            audited[key.kind] += amount
    if any(occupied[kind] != audited[kind] for kind in resources):
        raise RuntimeError("Integrated executor occupancy diverges from the resource ledger")
    if policy == "hera":
        engine.metadata["demand_probe_final"] = asdict(engine.scheduler.demands.observe())
    jobs = list(jrows.values())
    live = {lease.owner_id for lease in end_state.allocations if lease.state.active}
    if live != set(active):
        raise RuntimeError("Ledger active owners differ from the executor")
    unscheduled = [key for key, row in jrows.items() if row["completion_s"] is None]
    ratios = {kind: integrated[kind] / (capacities[kind] * now) if now and capacities[kind] else None for kind in resources}
    scopes = ("gpu", "cpu", "ram", "parent_cpu_budget") if tracks_parent else ("gpu", "cpu", "ram")
    reservations = {name: (ratios[kind], f"shared ledger {kind} integral / capacity-time")
                    for name, kind in zip(scopes, resources, strict=True)}
    system = "rubick" if policy == "rubick-fallback" else policy
    timing_scope = engine.metadata.get("timing_scope", {}).get("total", f"{system} scheduling")
    metrics = summarize(system, jobs, rounds, reservations, timing_scope)
    timing = {"initialization_wall_ns": executor_init_wall, "initialization_cpu_ns": executor_init_cpu,
              "scheduler_core_wall_ns": metrics["scheduler_wall_time"].value,
              "scheduler_core_cpu_ns": metrics["scheduler_cpu_time"].value,
              "diagnostics_wall_ns": observer.wall_ns, "diagnostics_cpu_ns": observer.cpu_ns,
              "round_log_wall_ns": round_log_wall_ns, "round_log_cpu_ns": round_log_cpu_ns}
    if policy == "rubick-fallback" or any("fallback" in row for row in rounds):
        timing["fallback_phase_wall_ns"] = sum(row.get("fallback", {}).get("scheduler_wall_ns", 0) for row in rounds)
        timing["fallback_phase_cpu_ns"] = sum(row.get("fallback", {}).get("scheduler_cpu_ns", 0) for row in rounds)
    if waiting and engine.retry_needed and retries >= max_retries and stopped != "HORIZON_LIMIT":
        stopped = "RETRY_LIMIT"
    incomplete_reasons = explain_incomplete(snapshot, catalog, waiting, rounds, stopped)
    result = {"policy": engine.label, "condition": condition, "data_class": spec.get("data_class", "SYNTHETIC_FIXTURE"),
            "metadata": engine.metadata, "jobs": jobs, "rounds": rounds,
            "timing": timing, "diagnostics": observer.describe(),
            "round_log": {"mode": round_log, "sample_limit": round_sample_limit if round_log == "bounded" else None},
            "metrics": {key: asdict(metric) for key, metric in metrics.items()},
            "raw_reservation_integrals": {str(kind): integrated[kind] for kind in resources},
            "integral_observation_end_s": now,
            "scheduler_candidate_evaluations": (sum(row.get("round_evaluated", 0) for row in rounds)
                                                if policy == "hera" else None),
            "termination": "COMPLETE" if not unscheduled else "INCOMPLETE",
            "stop_reason": "ALL_JOBS_COMPLETE" if not unscheduled else stopped,
            "retry_events_s": retry_events, "incomplete_waiting_reasons": incomplete_reasons,
            "uncompleted_jobs": unscheduled, "never_submitted_before_stop": sorted(
                entry.job.job_id for entries in by_time.values() for entry in entries),
            "waiting_at_end": list(waiting), "active_leases_at_end": sorted(live),
            "claims_at_end": {str(key): value for key, value in end_state.usage().items()}}
    timing.update(end_to_end_wall_ns=perf_counter_ns()-wall_started, end_to_end_cpu_ns=process_time_ns()-cpu_started)
    return result


def explain_incomplete(inventory, catalog, waiting, rounds, stopped):
    """Only on an incomplete run, distinguish permanent capacity from a deferred choice."""
    if not waiting:
        return {}
    latest = {}
    for row in rounds:
        latest.update((item["job"], item["status"]) for item in row.get("decisions", ()))
    empty = ResourceStateSummary(inventory)
    reasons = {}
    for key, entry in waiting.items():
        single_node_plans = [t for t in catalog.for_job(entry.job, pareto=False) if len(t.plan.gpu.groups) == 1]
        all_plans_single_node = len(single_node_plans) == len(catalog.for_job(entry.job, pareto=False))
        possible = set()
        for template in single_node_plans:
            for node in empty.nodes:
                candidate = instance_on(empty, template, entry.job, node)
                if candidate:
                    possible.add(JointPlacementOptimizer.evaluate(candidate.allocation, empty).status)
        last = latest.get(key)
        if all_plans_single_node and possible <= {"FAIL"} and not any(t.allowed_placements is not None
                                                                       for t in single_node_plans):
            reason = "NO_PLAN_FITS_EMPTY_INVENTORY"
        elif stopped == "RETRY_LIMIT" or last == "SEARCH_INCOMPLETE":
            reason = "SEARCH_BUDGET_OR_RETRY_LIMIT"
        elif "PASS" in possible:
            reason = "NOT_ADMITTED_DESPITE_STATIC_FEASIBILITY"
        else:
            reason = "FEASIBILITY_UNRESOLVED"
        reasons[key] = {"reason": reason, "last_decision": last}
    return reasons
