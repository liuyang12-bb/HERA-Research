"""Arena-Crius-admission under a frozen-running-lease shared protocol."""
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import os
from time import perf_counter_ns
from unittest.mock import patch

from adapters.arena import upstream_directory
from adapters.observations import measured
from benchmark.fixture import ROOT
from experiments.hera.h2_9_2.resource_replay import reservation
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger
from hera.search.placement import PlacementTemplate


ARENA_SHA = "87b09e9109158e351803a940ef089b75d581485a"
NATIVE_ROOT = ROOT / "upstream" / "arena"
SCHEDULER_FILE = NATIVE_ROOT / "scheduler.py"
LABEL = "Arena-Crius-admission"
FALLBACK_LABEL = LABEL + " + bounded-node-fallback"


class ScopedArenaDatabase:
    """Expose the exact allowed optimal rows in the upstream query protocol."""

    def __init__(self, view, infeasible):
        self.view = view
        self.infeasible = infeasible
        self.queries = []

    def query_db(self, config, force_opt=False):
        key = (config.model_name, config.param_num, config.batch_size, config.gpu_type,
               config.num_hosts, config.num_devices_per_host)
        row = {"query": key, "force_opt": force_opt, "only_opt": config.only_opt}
        self.queries.append(row)
        if config.only_opt and not config.only_dp and not config.search_max:
            try:
                record = self.view.arena_lookup(key)
            except KeyError:
                pass
            else:
                rate = record.template.plan.batch.global_samples / record.template.seconds
                row.update(status="HIT", plan_id=record.plan_id, step_time_s=record.template.seconds,
                           throughput_samples_per_s=rate)
                return True, rate, None
        row["status"] = "OUTSIDE_VIEW"
        return False, self.infeasible, None


class ArenaAdmissionEpisode:
    label = LABEL
    retry_needed = False

    def __init__(self, snapshot, view, *, fallback_config=None, fallback_clock=perf_counter_ns, virtual_hardware=None):
        self.view = view
        self.fallback_config = fallback_config
        self._fallback_clock = fallback_clock
        self._failed_fallbacks = {}
        self.node_ids = tuple(sorted(node.node_id for node in snapshot.nodes))
        if fallback_config is not None:
            self.label = FALLBACK_LABEL
        self.ledger = IndexedResourceLedger(snapshot)
        self.source_hash = sha256(SCHEDULER_FILE.read_bytes()).hexdigest()
        self.job_membership = {}
        for key in sorted(view.allowed_execution_plan_ids):
            record = view.execution(key)
            if record.arena_key is None:
                raise ValueError("Arena's scalar admission interface cannot express this plan")
            self.job_membership.setdefault(record.template.plan.workload.key, []).append(record)
        for plans in self.job_membership.values():
            plans.sort(key=lambda plan: plan.template.plan.gpu.count)

        with upstream_directory(NATIVE_ROOT):
            from job.job import Job, ResourceQuota
            from macro.macro_def import EMPTY_JOB_ID, IDLE_STATUS, INFEASIBLE_THR, USED_STATUS
            from resources.hardware_specs import NODE_CAPACITY, gpu_specs_suite
            from resources.resource_abs import GPU, Node
            from scheduler import AblationOptions, Scheduler

            class ConstrainedScheduler(Scheduler):
                def _migration_search(self, *args, **kwargs):
                    result = super()._migration_search(*args, **kwargs)
                    self.migration_search_result = result[:5]
                    return result

                def _job_downgrade_search(self, *args, **kwargs):
                    # This native branch changes incumbents' quotas. Shared
                    # nonpreemptive execution excludes those search branches.
                    self.downgrade_excluded = True
                    return False, []

            self.Job, self.ResourceQuota = Job, ResourceQuota
            self.empty, self.idle, self.used = EMPTY_JOB_ID, IDLE_STATUS, USED_STATUS
            self.sku = snapshot.nodes[0].gpus[0].sku
            self.node_capacity = NODE_CAPACITY
            self.cards_per_node = len(snapshot.nodes[0].gpus)
            if any(len(node.gpus) != self.cards_per_node or any(g.sku != self.sku for g in node.gpus)
                   for node in snapshot.nodes):
                raise ValueError("Arena admission requires the scoped homogeneous GPU inventory")
            self.virtual_node_capacity = {}
            if virtual_hardware is None:
                profile = gpu_specs_suite[self.sku]
                specs = {"max_mem": profile.max_mem, "max_bw": profile.max_bw, "sm_num": profile.sm_sum}
            else:
                if (virtual_hardware.keys() != {"max_mem", "max_bw", "sm_num"}
                        or not all(record.template.plan.gpu.count == 1
                                   for rows in self.job_membership.values() for record in rows)):
                    raise ValueError("The virtual Arena projection requires a single-GPU view and named specs")
                specs = virtual_hardware
                self.virtual_node_capacity = {self.sku: self.cards_per_node}
            pool = {n.node_id: Node(n.node_id, n.node_id, "none", self.cards_per_node,
                                    [GPU(g.gpu_id, g.gpu_id, g.sku, n.node_id, specs) for g in n.gpus])
                    for n in snapshot.nodes}
            with patch.dict(os.environ, {"CRIUS_REVISION_MODE": "false",
                                         "CRIUS_PROF_DB_PATH": str(NATIVE_ROOT / "database" / "prof_database.pkl")}):
                self.scheduler = ConstrainedScheduler(
                    pool, [self.sku], AblationOptions(disable_migration=True, disable_htc=True,
                                                      disable_opportunistic=True), sched_with_opt=True)
            self.database = ScopedArenaDatabase(view, INFEASIBLE_THR)
            self.scheduler.db_querier = self.database
        self.metadata = {**view.describe(), "arena_upstream_sha": ARENA_SHA,
                         "native_functions": ["Scheduler._fit_one_job", "Scheduler._migration_search",
                                              "Scheduler._is_alloc_feasible", "Scheduler._get_delta_thr",
                                              "Scheduler._place_job"],
                         "migration_budget": 0, "running_changes": "EXCLUDED",
                         "shape_selection": "one native fit per visible shape; descending native structured gain",
                         "ordering": "arrival FIFO; first shared-feasible native proposal",
                         "timing_scope": {"total": "Arena native fit plus shared proposal checks and admission",
                                          "phases": "individual fit calls are nested wall/CPU intervals"}}
        if virtual_hardware is not None:
            self.metadata["virtual_hardware"] = {"sku": self.sku, "slots_per_node": self.cards_per_node, **virtual_hardware}
        if fallback_config is not None:
            self.metadata["fallback_settings"] = asdict(fallback_config)
            self.metadata["fallback_order"] = "after native admissions; FIFO jobs, native plan order, ascending other node ID"
            self.metadata["timing_scope"]["fallback"] = "nested external same-plan node attempts"

    def _projection(self):
        table = self.scheduler.resource_interface.get_crs_table()
        with self.ledger.read() as state:
            for devices in table.values():
                for card, row in devices.items():
                    owner = state.gpu_owner(card)
                    row.update(status=self.used if owner is not None else self.idle,
                               used_job_id=owner if owner is not None else self.empty)
        return table

    def _native_proposal(self, at, entry, record, table):
        plan = record.template.plan
        _, version, batch, _, _, count = record.arena_key
        model = record.arena_key[0]
        key = entry.job.job_id
        native_job = self.Job({"job_id": key, "alias": key, "sub_time": entry.arrival + 1,
                               "deadline": at + 100000, "iter_num": entry.job.remaining_optimizer_steps,
                               "resource_quota": self.ResourceQuota(key, count, self.sku, locality=[count]),
                               "model_name": f"{model}__{version}", "batch_size": batch})
        self.scheduler.init_timer(at + 1)
        self.scheduler.migration_search_result = None
        self.scheduler.downgrade_excluded = False
        self.database.queries.clear()
        if self.virtual_node_capacity:
            with patch.dict(self.node_capacity, self.virtual_node_capacity):
                (ok, proposed, budget_left), clocks = measured(self.scheduler._fit_one_job, table, native_job, 0, 0)
        else:
            (ok, proposed, budget_left), clocks = measured(self.scheduler._fit_one_job, table, native_job, 0, 0)
        search = self.scheduler.migration_search_result
        row = {"job": key, "plan_id": plan.plan_id, "requested_gpu_count": count,
               "function": "Scheduler._fit_one_job", "upstream_sha": ARENA_SHA,
               "source_file": "upstream/arena/scheduler.py", "source_file_sha256": self.source_hash,
               "timing_role": "subphase", **clocks, "native_fit": bool(ok), "migration_budget_left": budget_left,
               "downgrade_branch_excluded": self.scheduler.downgrade_excluded,
               "profile_queries": list(self.database.queries), "native_gain_samples_per_s": search[2] if ok else None,
               "proposed_gpu_ids_by_node": {}, "unsupported_changes": []}
        if ok:
            placed = defaultdict(list)
            for node_id, devices in proposed.items():
                for card, detail in devices.items():
                    owner = detail["used_job_id"]
                    previous = table[node_id][card]["used_job_id"]
                    if previous != self.empty and owner != previous:
                        row["unsupported_changes"].append({"gpu_id": card, "old_owner": previous, "new_owner": owner})
                    if owner == key:
                        placed[node_id].append(card)
            row["proposed_gpu_ids_by_node"] = dict(placed)
        return row

    def _attempt(self, job, record, proposal):
        if proposal["unsupported_changes"]:
            return {"status": "REJECTED_RUNNING_CHANGE"}, None
        placed = proposal["proposed_gpu_ids_by_node"]
        if len(placed) != 1:
            return {"status": "REJECTED_UNSUPPORTED_LAYOUT"}, None
        node, cards = next(iter(placed.items()))
        if len(cards) != record.template.plan.gpu.count:
            return {"status": "REJECTED_UNSUPPORTED_GPU_COUNT"}, None
        return self._admit_cards(job, record, node, cards)

    def _admit_cards(self, job, record, node, cards):
        template = record.template
        group, = template.plan.gpu.groups
        with self.ledger.read() as state:
            devices = tuple(state.resource_maps[1][card][1] for card in cards)
            concrete = PlacementTemplate(((group.role, node, devices),), ())
            candidate = template.bind(job, concrete.bind(template, state), state)
            if candidate is None:
                return {"status": "REJECTED_PLACEMENT_SCOPE"}, None
            try:
                lease = self.ledger.reserve_and_commit(candidate.allocation, candidate.generation)
            except AdmissionRejected as error:
                return {"status": "REJECTED_HARD_GATE", "checks": [
                    asdict(check) for check in error.report.checks if check.status != "PASS"]}, None
            row = reservation(candidate, lease)
        return {"status": "STARTED", "allocation": row}, row

    def _admit(self, at, waiting):
        starts, decisions = [], []
        with patch.dict(self.node_capacity, {self.sku: self.cards_per_node}):
            for key, entry in waiting.items():
                table = self._projection()
                records = self.job_membership[entry.job.workload.key]
                proposals = [self._native_proposal(at, entry, record, table) for record in records]
                attempt_order = sorted((p for p in proposals if p["native_fit"]),
                                       key=lambda p: -p["native_gain_samples_per_s"])
                attempts = []
                status = "POLICY_NO_OFFER"
                for proposal in attempt_order:
                    outcome, allocation = self._attempt(entry.job, self.view.execution(proposal["plan_id"]), proposal)
                    attempts.append({"plan_id": proposal["plan_id"], **outcome})
                    status = outcome["status"]
                    if allocation is not None:
                        starts.append((entry.job, allocation))
                        break
                decisions.append({"job": key, "status": status, "native_proposals": proposals,
                                  "admission_attempts": attempts})
        audit = {"decisions": decisions}
        if self.fallback_config is not None:
            (extra, result), timing = measured(self._bounded_fallback, waiting, decisions)
            starts.extend(extra)
            self.retry_needed = result["retry_needed"]
            audit["fallback"] = {"timing_role": "subphase", **timing, **result}
        return starts, audit

    def _alternate_nodes(self, decision):
        proposals = {row["plan_id"]: row for row in decision["native_proposals"]}
        for attempt in decision["admission_attempts"]:
            proposal = proposals[attempt["plan_id"]]
            placed = proposal["proposed_gpu_ids_by_node"]
            if len(placed) != 1 or proposal["unsupported_changes"]:
                continue
            record = self.view.execution(proposal["plan_id"])
            (original,) = placed
            if len(placed[original]) == record.template.plan.gpu.count:
                for node in self.node_ids:
                    if node != original:
                        yield record, node

    def _bounded_fallback(self, waiting, decisions):
        cfg, clock = self.fallback_config, self._fallback_clock
        deadline = cfg.expires_at(clock)
        starts, attempts, job_limit_hits = [], [], []
        visited_jobs = visited_candidates = seen_skips = 0
        exhaustion = None
        for decision in decisions:
            key = decision["job"]
            if decision["status"] == "STARTED":
                self._failed_fallbacks.pop(key, None)
                continue
            if not decision["admission_attempts"]:
                continue
            visited_jobs += 1
            if deadline is not None and clock() >= deadline:
                exhaustion = "ROUND_TIME"
                break
            job, seen = waiting[key].job, self._failed_fallbacks.setdefault(key, set())
            job_checks = 0
            for record, node in self._alternate_nodes(decision):
                visited_candidates += 1
                if deadline is not None and clock() >= deadline:
                    exhaustion = "ROUND_TIME"
                    break
                count = record.template.plan.gpu.count
                with self.ledger.read() as state:
                    cards = tuple(card.gpu_id for card in state.resource_maps[0][node].gpus
                                  if state.gpu_owner(card.gpu_id) is None)[:count]
                option = (record.plan_id, node, cards)
                if option in seen:
                    seen_skips += 1
                    continue
                if len(attempts) >= cfg.max_checks_per_round:
                    exhaustion = "ROUND_CHECKS"
                    break
                if job_checks >= cfg.max_candidates_per_job:
                    job_limit_hits.append(key)
                    break
                if len(cards) < count:
                    outcome, allocation = {"status": "REJECTED_GPU_SLOTS"}, None
                else:
                    outcome, allocation = self._admit_cards(job, record, node, cards)
                job_checks += 1
                attempts.append({"job": key, "plan_id": record.plan_id, "node": node, "gpu_ids": cards, **outcome})
                if allocation is None:
                    seen.add(option)
                    continue
                self._failed_fallbacks.pop(key, None)
                starts.append((job, allocation))
                decision.update(native_status=decision["status"], status="STARTED", admission_path="bounded-node-fallback")
                break
            if exhaustion:
                break
        return starts, {"checks": len(attempts), "successes": len(starts), "attempts": attempts,
                        "job_limit_hits": job_limit_hits, "round_exhaustion": exhaustion,
                        "visited_jobs": visited_jobs, "visited_candidates": visited_candidates, "seen_skips": seen_skips,
                        "retry_needed": bool(exhaustion or job_limit_hits)}

    def admit(self, at, arrivals, waiting, running):
        (starts, audit), clocks = measured(self._admit, at, waiting)
        return starts, {"at": at, **clocks, **audit}

    def release(self, key):
        self.ledger.release(key)
        self._failed_fallbacks.clear()
