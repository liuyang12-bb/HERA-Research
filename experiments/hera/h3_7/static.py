"""A fixed-plan FIFO baseline using the shared resource checker and ledger."""
from dataclasses import asdict

from adapters.observations import measured
from experiments.hera.h2_9_2.resource_replay import instance_on, reservation
from hera.ledger import AdmissionRejected
from hera.ledger.indexed import IndexedResourceLedger
from hera.search.budget import SearchBudgetManager


class StaticEpisode:
    def __init__(self, snapshot, view, config, label):
        self.ledger = IndexedResourceLedger(snapshot)
        self.config = config
        self.view = view
        self.catalog = view.catalog()
        self.label = label
        self.retry_needed = False
        self.metadata = {**view.describe(), "order": "FIFO, ascending node ID, first free GPU",
                         "timing_scope": {"total": "FIFO traversal, placement attempts and shared admission"},
                         "search_settings": asdict(config)}

    def admit(self, at, arrivals, waiting, running):
        (starts, row), timing = measured(self._scan, waiting)
        return starts, {"at": at, **row, **timing}

    def _scan(self, waiting):
        manager = SearchBudgetManager(self.config)
        starts, decisions, reason = [], [], None
        for entry in waiting.values():
            budget = manager.start_job()
            if not budget.available():
                reason = sorted(budget.reasons)[0]
                break
            (template,) = self.catalog.for_job(entry.job)
            checks = []
            owner = entry.job.job_id
            status = "NO_PLACEMENT"
            with self.ledger.read() as state:
                for node in state.nodes:
                    if not budget.available():
                        reason = sorted(budget.reasons)[0]
                        status = "DEFERRED_BUDGET"
                        break
                    budget.consume()
                    candidate = instance_on(state, template, entry.job, node)
                    if candidate is None:
                        checks.append({"node": node.node_id, "status": "NO_GPU_SLOT"})
                        continue
                    try:
                        lease = self.ledger.reserve_and_commit(candidate.allocation, candidate.generation)
                    except AdmissionRejected as error:
                        checks.append({"node": node.node_id, "status": "REJECTED_HARD_GATE",
                                       "checks": [asdict(c) for c in error.report.checks if c.status != "PASS"]})
                        continue
                    starts.append((entry.job, reservation(candidate, lease)))
                    status = "STARTED"
                    checks.append({"node": node.node_id, "status": status})
                    break
            decisions.append({"job": owner, "status": status, "plan_id": template.plan.plan_id, "attempts": checks})
            if reason:
                break
        self.retry_needed = reason is not None
        return starts, {"decisions": decisions, "round_exhaustion": reason, "round_evaluated": manager.round_evaluated}

    def release(self, owner):
        self.ledger.release(owner)
