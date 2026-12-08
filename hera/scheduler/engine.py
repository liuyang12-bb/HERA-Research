"""FIFO admission rounds with a shared H2.1 ledger and a replaceable ordering policy."""

from dataclasses import dataclass
from time import perf_counter_ns

from hera.candidates import GeneratedCandidate
from hera.ledger import GenerationConflict, LedgerError, NodeResourceLedger
from hera.models import Job
from hera.placement import JointPlacementOptimizer
from hera.resources import AllocationLease, ResourceSnapshot

from .policies import CandidateEvaluation, Score


@dataclass(frozen=True, slots=True)
class SchedulingDecision:
    job_id: str
    generation: int
    outcome: str
    evaluations: tuple[CandidateEvaluation, ...]
    ranking: tuple[str, ...]
    attempted: tuple[str, ...]
    selected: GeneratedCandidate | None = None
    lease: AllocationLease | None = None
    score: Score | None = None
    error: str | None = None
    duration_ns: int = 0


class Scheduler:
    def __init__(self, ledger: NodeResourceLedger, policy, *, optimizer=None):
        self.ledger = ledger
        self.policy = policy
        self.optimizer = optimizer if optimizer is not None else JointPlacementOptimizer()

    def schedule(self, snapshot: ResourceSnapshot, jobs, candidates) -> tuple[SchedulingDecision, ...]:
        """Process jobs in supplied order. Each job sees holds committed earlier in the round."""
        if snapshot != self.ledger.snapshot():
            raise GenerationConflict("Scheduling round received an obsolete snapshot")
        return tuple(self._schedule_one(job, tuple(candidates.get(job.job_id, ()))) for job in jobs)

    def _schedule_one(self, job: Job, options) -> SchedulingDecision:
        start = perf_counter_ns()
        snapshot = self.ledger.snapshot()
        if any(option.allocation.job != job for option in options):
            raise ValueError(f"Candidate belongs to a different submission than {job.job_id}")
        if len({option.candidate_id for option in options}) != len(options):
            raise ValueError("Scheduling needs a deduplicated candidate set")
        if len({option.allocation.plan.batch.global_samples for option in options}) > 1:
            raise ValueError("One job cannot compare different global optimizer-step batch sizes")
        evaluations = tuple(CandidateEvaluation(
            option, self.optimizer.evaluate(option.allocation, snapshot),
            self.optimizer.gpu_visible(option.allocation, snapshot),
        ) for option in options)
        ranked = tuple(self.policy.rank(snapshot, job, evaluations)) if job.remaining_optimizer_steps else ()
        checked = {id(evaluation) for evaluation in evaluations}
        ranked_ids = [id(item.evaluation) for item in ranked]
        if not set(ranked_ids) <= checked or len(set(ranked_ids)) != len(ranked_ids):
            raise ValueError("Policy must rank distinct evaluations from the shared checker")
        ranking = tuple(item.evaluation.option.candidate_id for item in ranked)
        attempted = []
        for choice in ranked:
            option = choice.evaluation.option
            attempted.append(option.candidate_id)
            if not choice.evaluation.eligible:
                continue
            try:
                reserved = self.ledger.reserve(option.allocation, snapshot.generation)
            except LedgerError as error:
                return SchedulingDecision(
                    job.job_id, snapshot.generation, "RETRY", evaluations, ranking, tuple(attempted),
                    error=str(error), duration_ns=perf_counter_ns() - start,
                )
            try:
                committed = self.ledger.commit(reserved.lease_id)
            except Exception:
                self.ledger.rollback(reserved.lease_id)
                raise
            return SchedulingDecision(
                job.job_id, snapshot.generation, "STARTED", evaluations, ranking, tuple(attempted),
                option, committed, choice.score, duration_ns=perf_counter_ns() - start,
            )
        return SchedulingDecision(
            job.job_id, snapshot.generation, "DEFERRED", evaluations, ranking,
            tuple(attempted), duration_ns=perf_counter_ns() - start,
        )
