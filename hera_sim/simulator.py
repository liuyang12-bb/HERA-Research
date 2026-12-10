"""A nonpreemptive discrete-event executor independent of the scheduling policy."""
from dataclasses import dataclass
from math import floor, isfinite

from .events import EventEngine, Kind
from .metrics import ReservationMeter, summarize


@dataclass(frozen=True, slots=True)
class Running:
    start: float
    end: float
    job: object
    allocation: dict
    lease: object

    def attained(self, at):
        return min(self.job.remaining_optimizer_steps, max(0, floor((at - self.start) / self.allocation["step_s"])))


def finish_time(at, job, step_s):
    """Advance only work bound to the particular admitted plan."""
    duration = job.remaining_optimizer_steps * step_s
    end = at + duration
    if not isfinite(end) or end <= at:
        raise ValueError("The allocated plan has no positive finite simulation duration")
    return end


class Simulator:
    def __init__(self, snapshot, submissions, adapter, config):
        self.adapter, self.config = adapter, config
        self.engine = EventEngine()
        self.meter = ReservationMeter(snapshot)
        self.entries = {entry.job.job_id: entry for entry in submissions}
        if len(self.entries) != len(submissions) or not self.entries or snapshot.allocations:
            raise ValueError("Simulation needs fresh resources and unique submitted jobs")
        self.jobs = {key: {"job_id": key, "workload": entry.kind, "model": entry.job.workload.model_revision,
                          "workload_id": entry.job.workload.key, "arrival_s": entry.arrival,
                          "global_batch": entry.global_batch, "priority": entry.priority,
                          "submitted_optimizer_steps": entry.job.remaining_optimizer_steps,
                          "start_s": None, "finish_s": None, "wait_s": None,
                          "execution_s": None, "jct_s": None, "status": "FUTURE", "allocation": None}
                     for key, entry in self.entries.items()}
        for entry in submissions:
            self.engine.push(entry.arrival, Kind.JOB_ARRIVAL, entry.job.job_id)
        self.waiting, self.running = {}, {}
        self.arrivals, self.rounds, self.events = [], [], []
        self._trigger_at = self._retry_at = None
        self._idle_retries = 0
        self._unfinished = len(self.jobs)

    def _schedule_at(self, at):
        if self._trigger_at != at:
            self._trigger_at = at
            self.engine.push(at, Kind.SCHEDULING_TRIGGER)

    def _schedule(self, at):
        self._trigger_at = None
        if not self.waiting:
            return
        starts, audit = self.adapter.schedule(at, tuple(self.arrivals), self.waiting, self.running)
        self.arrivals.clear()
        audit["at_s"] = at
        audit["committed"] = [x.job_id for x in starts]
        self.rounds.append(audit)
        for launch in starts:
            if launch.job_id not in self.waiting:
                raise RuntimeError("The adapter returned a job that was not waiting")
            del self.waiting[launch.job_id]
            self.engine.push(at, Kind.JOB_START, launch)
        if starts:
            self._idle_retries = 0
        rolls = bool(audit.get("rolling_progress"))
        if self.waiting and self.adapter.retry_needed and (rolls or self._idle_retries < self.config.max_idle_retries):
            retry = at + self.config.retry_s
            if retry <= at:
                raise ValueError("The positive retry delay must advance the current timestamp")
            if self._retry_at is None or retry < self._retry_at:
                self._retry_at = retry
                self.engine.push(retry, Kind.JOB_RETRY, rolls)
        else:
            self._retry_at = None

    def _start(self, at, launch):
        owner, allocation = launch.job_id, launch.allocation
        job = self.entries[owner].job
        with self.adapter.ledger.read() as state:
            leases = tuple(l for l in state.leases_for(owner) if l.state == "COMMITTED")
        if len(leases) != 1 or leases[0].plan_id != allocation["plan_id"]:
            raise RuntimeError("A simulator launch requires one matching committed lease")
        if self.jobs[owner]["status"] != "WAITING":
            raise RuntimeError("Only a waiting job can start")
        end = finish_time(at, job, allocation["step_s"])
        run = Running(at, end, job, allocation, leases[0])
        self.running[owner] = run
        self.meter.change(run.lease, 1, at)
        self.jobs[owner].update(status="RUNNING", start_s=at, wait_s=at - self.jobs[owner]["arrival_s"],
                                allocation=allocation)
        self.engine.push(end, Kind.JOB_COMPLETION, owner)

    def _handle(self, event):
        at, payload, kind = event.at, event.payload, event.kind
        if kind == Kind.JOB_COMPLETION:
            run = self.running[payload]
            row = self.jobs[payload]
            row.update(status="COMPLETED", finish_s=at, execution_s=at - run.start, jct_s=at - row["arrival_s"])
            self._unfinished -= 1
            self.engine.push(at, Kind.RESOURCE_RELEASE, payload)
        elif kind == Kind.RESOURCE_RELEASE:
            run = self.running.pop(payload)
            self.adapter.release(payload)
            self.meter.change(run.lease, -1, at)
            self._idle_retries = 0
            self._schedule_at(at)
        elif kind == Kind.JOB_ARRIVAL:
            entry = self.entries[payload]
            self.waiting[payload] = entry
            self.arrivals.append(entry)
            self.jobs[payload]["status"] = "WAITING"
            self._idle_retries = 0
            self._schedule_at(at)
        elif kind == Kind.JOB_RETRY:
            if at == self._retry_at:
                self._retry_at = None
                self._idle_retries += int(not payload)
                self._schedule_at(at)
        elif kind == Kind.SCHEDULING_TRIGGER:
            self._schedule(at)
        elif kind == Kind.JOB_START:
            self._start(at, payload)

    def run(self):
        end = 0.
        while self.engine:
            if self.engine.peek_time() > self.config.horizon_s:
                end = self.config.horizon_s
                break
            event = self.engine.pop()
            end = event.at
            if (self.config.diagnostics == "full" or
                    (self.config.diagnostics == "sampled" and len(self.events) < self.config.audit_limit)):
                payload = event.payload.job_id if event.kind == Kind.JOB_START else event.payload
                self.events.append({"at_s": end, "event": event.kind.name, "order": event.sequence,
                                    "job_id": None if event.kind == Kind.JOB_RETRY else payload})
            self._handle(event)
            if self._unfinished == 0 and not self.running:
                break
        self.meter.advance(end)
        self.adapter.ledger.validate()
        snapshot = self.adapter.ledger.snapshot()
        self.meter.reconcile(snapshot)
        if {l.owner_id for l in snapshot.allocations if l.state.active} != self.running.keys():
            raise RuntimeError("Active simulated owners differ from the committed ledger")
        rows = list(self.jobs.values())
        for owner, row in self.jobs.items():
            attained = (row["submitted_optimizer_steps"] if row["finish_s"] is not None else
                        self.running[owner].attained(end) if owner in self.running else 0)
            row["remaining_optimizer_steps"] = row["submitted_optimizer_steps"] - attained
        metrics = summarize(rows, self.rounds, self.meter)
        return {
            "termination": "COMPLETE" if not metrics["incomplete_jobs"] else "HORIZON" if self.engine else "NO_FUTURE_PROGRESS",
            "simulation_end_s": end, "jobs": rows, "rounds": self.rounds, "events": self.events,
            "diagnostics": self.config.diagnostics, "metrics": metrics, "reservation_events": self.meter.series,
            "reservation_capacity": dict(self.meter.capacities), "reservation_integrals": dict(self.meter.integrated),
            "claims_at_end": {str(k): v for k, v in snapshot.usage().items()},
            "adapter": self.adapter.get_metrics(),
        }
