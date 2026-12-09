"""A bounded CPU event replay. It neither loads nor starts a training runtime."""

from dataclasses import dataclass, field
import heapq
from itertools import count
from math import isfinite
from time import perf_counter_ns

from hera.candidates import CandidateSet
from hera.models import EvidenceStatus, Job
from hera.resources import ResourceKind

from .engine import Scheduler, SchedulingDecision
from .fragmentation import FragmentationEstimator, residual_resources


@dataclass(frozen=True, slots=True)
class JobSubmit:
    at: float
    job: Job


@dataclass(frozen=True, slots=True)
class JobComplete:
    at: float
    owner_id: str
    lease_id: str


@dataclass(frozen=True, slots=True)
class SimulatedExecution:
    service_seconds: float
    failure: str | None = None

    def __post_init__(self):
        if not isfinite(self.service_seconds) or self.service_seconds < 0:
            raise ValueError("Modeled service time must be finite and nonnegative")
        if self.failure is None and self.service_seconds == 0:
            raise ValueError("A simulated success requires positive service time")
        if self.failure is not None and (not self.failure or self.service_seconds != 0):
            raise ValueError("A resource violation terminates at startup")


@dataclass(frozen=True, slots=True)
class _ExecutionFailure:
    at: float
    owner_id: str
    lease_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ResourceRelease:
    at: float
    owner_id: str
    lease_id: str


@dataclass(frozen=True, slots=True)
class SchedulingRound:
    at: float


@dataclass(frozen=True, slots=True)
class RoundRecord:
    at: float
    elapsed_ns: int
    decisions: tuple[SchedulingDecision, ...]
    residual: dict


@dataclass(frozen=True, slots=True)
class ReplayResult:
    horizon_seconds: float
    submissions: dict
    starts: dict
    completions: dict
    pending: tuple[str, ...]
    running: tuple[str, ...]
    rounds: tuple[RoundRecord, ...]
    events: tuple[tuple[float, str, str], ...]
    candidate_sets: dict
    generation_ns: dict
    utilization: dict
    average_fragmentation: float | None
    final_residual: dict
    mean_jct_seconds: float | None
    completed_samples: int | None
    observation_end_seconds: float
    termination: str
    failures: dict[str, str] = field(default_factory=dict)


_PRIORITY = {JobComplete: 0, _ExecutionFailure: 0, ResourceRelease: 1, JobSubmit: 2, SchedulingRound: 3}
_UTIL_KINDS = (ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM)


class _Occupancy:
    def __init__(self, snapshot, fragmentation):
        self.last = 0.0
        self.fragmentation = fragmentation
        limits = snapshot.capacity_limits()
        self.keys = {kind: [key for key in limits if key.kind == kind and
                           (kind == ResourceKind.GPU_SLOT or key.domain_id is None)] for kind in _UTIL_KINDS}
        self.capacity = {}
        for kind, keys in self.keys.items():
            values = [limits[key] for key in keys]
            self.capacity[kind] = None if None in values else sum(values)
        self.area = dict.fromkeys(_UTIL_KINDS, 0.0)
        self.frag_area = 0.0
        self.frag_duration = 0.0

    def advance(self, time, snapshot):
        elapsed = time - self.last
        if not elapsed:
            return
        usage = snapshot.usage()
        for kind, keys in self.keys.items():
            self.area[kind] += elapsed * sum(usage.get(key, 0) for key in keys)
        score = self.fragmentation.observe(snapshot).score
        if score is not None:
            self.frag_area += elapsed * score
            self.frag_duration += elapsed
        self.last = time

    def utilization(self, horizon):
        return {kind.value: self.area[kind] / (horizon * capacity) if horizon and capacity else None
                for kind, capacity in self.capacity.items()}


class TraceReplay:
    def __init__(self, scheduler: Scheduler, candidate_provider, *, fragmentation=None, execution_model=None):
        self.scheduler = scheduler
        self.provider = candidate_provider
        self.execution_model = execution_model
        self.fragmentation = fragmentation if fragmentation is not None else FragmentationEstimator()

    def run(self, events, *, horizon_seconds: float, simulate_execution: bool = False,
            drain: bool = False) -> ReplayResult:
        """Replay within a fixed window or drain the event queue up to its safety limit."""
        if not isfinite(horizon_seconds) or horizon_seconds <= 0:
            raise ValueError("Replay horizon must be finite and positive")
        state = _ReplayState(self, horizon_seconds, simulate_execution, drain)
        for event in events:
            state.enqueue(event)
        return state.run()


class _ReplayState:
    def __init__(self, replay, horizon, simulate_execution, drain):
        self.scheduler = replay.scheduler
        self.provider = replay.provider
        self.execution_model = replay.execution_model
        self.failures = {}
        self.horizon = horizon
        self.simulate_execution = simulate_execution
        self.drain = drain
        self.ledger = self.scheduler.ledger
        self.heap = []
        self.sequence = count()
        self.round_times = set()
        self.pending = {}
        self.running = {}
        self.submissions = {}
        self.starts = {}
        self.completions = {}
        self.candidates: dict[str, CandidateSet] = {}
        self.generation_ns = {}
        self.rounds = []
        self.events = []
        self.clock = 0.0
        self.occupancy = _Occupancy(self.ledger.snapshot(), replay.fragmentation)

    def enqueue(self, event):
        if not isfinite(event.at) or event.at < self.clock:
            raise ValueError("Replay cannot enqueue an event in the past or at a non-finite time")
        if isinstance(event, SchedulingRound):
            if event.at in self.round_times:
                return
            self.round_times.add(event.at)
        heapq.heappush(self.heap, (event.at, _PRIORITY[type(event)], next(self.sequence), event))

    def run(self):
        while self.heap and self.heap[0][0] <= self.horizon:
            self.clock, _, _, event = heapq.heappop(self.heap)
            self.occupancy.advance(self.clock, self.ledger.snapshot())
            if isinstance(event, JobSubmit):
                self.submit(event)
            elif isinstance(event, JobComplete):
                self.complete(event)
            elif isinstance(event, _ExecutionFailure):
                self.fail(event)
            elif isinstance(event, ResourceRelease):
                self.release(event)
            else:
                self.round_times.remove(event.at)
                self.schedule(event)
        snapshot = self.ledger.snapshot()
        observation_end = self.horizon
        termination = "FIXED_WINDOW"
        if self.drain:
            if self.heap:
                termination = "SAFETY_LIMIT"
            else:
                observation_end = self.clock
                if self.pending or self.running:
                    termination = "BLOCKED"
                else:
                    termination = "EXECUTION_FAILURE" if self.failures else "COMPLETE"
        self.occupancy.advance(observation_end, snapshot)
        self.ledger.validate()
        jct = (sum(at - self.submissions[owner] for owner, at in self.completions.items()) / len(self.completions)
               if self.completions else None)
        workload_keys = {(option.allocation.job.workload.key, option.allocation.plan.batch.global_samples)
                         for pool in self.candidates.values() for option in pool.options}
        completed_samples = None
        submitted_with_plans = all(pool.options for pool in self.candidates.values())
        if len(workload_keys) == 1 and submitted_with_plans and self.simulate_execution and self.completions:
            completed_samples = sum(
                self.starts[owner].selected.allocation.job.remaining_optimizer_steps
                * self.starts[owner].selected.allocation.plan.batch.global_samples
                for owner in self.completions
            )
        frag = (self.occupancy.frag_area / self.occupancy.frag_duration
                if self.occupancy.frag_duration else None)
        return ReplayResult(
            self.horizon, self.submissions, self.starts, self.completions, tuple(self.pending), tuple(self.running),
            tuple(self.rounds), tuple(self.events), self.candidates, self.generation_ns,
            self.occupancy.utilization(observation_end), frag, residual_resources(snapshot), jct, completed_samples,
            observation_end, termination, self.failures,
        )

    def submit(self, event):
        job = event.job
        if job.job_id in self.submissions or not job.remaining_optimizer_steps:
            raise ValueError(f"Duplicate submission or zero remaining steps: {job.job_id}")
        start = perf_counter_ns()
        self.candidates[job.job_id] = self.provider(job)
        self.generation_ns[job.job_id] = perf_counter_ns() - start
        self.submissions[job.job_id] = event.at
        self.pending[job.job_id] = job
        self.events.append((event.at, "JobSubmit", job.job_id))
        self.enqueue(SchedulingRound(event.at))

    def schedule(self, event):
        snapshot = self.ledger.snapshot()
        start = perf_counter_ns()
        decisions = self.scheduler.schedule(
            snapshot, tuple(self.pending.values()),
            {owner: self.candidates[owner].options for owner in self.pending},
        )
        elapsed = perf_counter_ns() - start
        self.rounds.append(RoundRecord(event.at, elapsed, decisions, residual_resources(self.ledger.snapshot())))
        self.events.append((event.at, "SchedulingRound", ""))
        for decision in decisions:
            if decision.lease is None:
                continue
            owner = decision.job_id
            job = self.pending.pop(owner)
            self.starts[owner] = decision
            self.running[owner] = decision.lease.lease_id
            timing = decision.selected.prediction.iteration_time
            if not self.simulate_execution or timing.status not in (EvidenceStatus.EXACT, EvidenceStatus.MEASURED):
                continue
            if self.execution_model is None:
                duration = job.remaining_optimizer_steps * timing.value
            else:
                execution = self.execution_model(decision.selected)
                if execution.failure is not None:
                    self.enqueue(_ExecutionFailure(event.at, owner, decision.lease.lease_id, execution.failure))
                    continue
                duration = execution.service_seconds
            finish = event.at + duration
            if not isfinite(finish):
                raise ValueError("Simulated completion time is not finite")
            self.enqueue(JobComplete(finish, owner, decision.lease.lease_id))

    def complete(self, event):
        if self.running.get(event.owner_id) != event.lease_id or event.owner_id in self.completions:
            return
        self.completions[event.owner_id] = event.at
        self.events.append((event.at, "JobComplete", event.owner_id))
        self.enqueue(ResourceRelease(event.at, event.owner_id, event.lease_id))

    def fail(self, event):
        if self.running.get(event.owner_id) != event.lease_id:
            return
        self.failures[event.owner_id] = event.reason
        self.events.append((event.at, "ExecutionFailure", event.owner_id))
        self.enqueue(ResourceRelease(event.at, event.owner_id, event.lease_id))

    def release(self, event):
        if self.running.get(event.owner_id) != event.lease_id:
            return
        if event.owner_id not in self.completions and event.owner_id not in self.failures:
            return
        self.ledger.release(event.owner_id)
        del self.running[event.owner_id]
        self.events.append((event.at, "ResourceRelease", event.owner_id))
        self.enqueue(SchedulingRound(event.at))
