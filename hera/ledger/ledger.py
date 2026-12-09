"""Atomic, in-memory resource leases under one process-wide ledger lock."""

from dataclasses import dataclass, replace
from collections import defaultdict
from threading import Lock
from uuid import uuid4

from hera.resources import (
    AllocationLease, ConstraintCheck, FeasibilityResult, FeasibilityStatus,
    LeaseState, ResourceKey, ResourceKind, ResourceSnapshot, check_candidate_feasibility,
)
from hera.models import AllocationCandidate


class LedgerError(RuntimeError):
    pass


class GenerationConflict(LedgerError):
    pass


class LeaseStateError(LedgerError):
    pass


class AdmissionRejected(LedgerError):
    def __init__(self, report: FeasibilityResult):
        self.report = report
        super().__init__(f"Candidate feasibility is {report.status}")


@dataclass(frozen=True, slots=True)
class AuditEvent:
    sequence: int
    action: str
    outcome: str
    generation_before: int
    generation_after: int
    owner_id: str | None
    lease_id: str | None
    reason: str
    checks: tuple[ConstraintCheck, ...] = ()
    version: int = 1


class NodeResourceLedger:
    """Own the only writable snapshot. Active reservations spend the same budget as commits."""

    def __init__(self, initial: ResourceSnapshot):
        self._lock = Lock()
        self._validate_snapshot(initial)
        self._state = initial
        self._audit: list[AuditEvent] = []

    def snapshot(self) -> ResourceSnapshot:
        with self._lock:
            return self._state

    def audit_log(self) -> tuple[AuditEvent, ...]:
        with self._lock:
            return tuple(self._audit)

    def validate(self) -> None:
        with self._lock:
            self._validate_snapshot(self._state)

    @staticmethod
    def _validate_snapshot(snapshot: ResourceSnapshot) -> None:
        lease_ids = set()
        active_owners = set()
        released_owners = set()
        for lease in snapshot.allocations:
            if not lease.lease_id or not lease.owner_id or lease.lease_id in lease_ids:
                raise LedgerError("Lease IDs must be unique and each lease needs an owner")
            lease_ids.add(lease.lease_id)
            if not 0 <= lease.reserved_generation <= lease.updated_generation <= snapshot.generation:
                raise LedgerError("Lease generation is inconsistent with snapshot generation")
            if lease.state.active:
                if lease.owner_id in active_owners:
                    raise LedgerError("An owner has multiple active leases")
                active_owners.add(lease.owner_id)
                claim_keys = {claim.key for claim in lease.claims}
                if len(claim_keys) != len(lease.claims):
                    raise LedgerError("An active lease contains duplicate resource domains")
                if any(claim.key.kind == ResourceKind.GPU_SLOT and claim.amount != 1
                       for claim in lease.claims):
                    raise LedgerError("Physical GPU ownership must be assigned in whole slots")
                NodeResourceLedger._validate_claim_structure(lease, snapshot)
            elif lease.state == LeaseState.RELEASED:
                if lease.owner_id in released_owners:
                    raise LedgerError("An owner cannot be released more than once")
                released_owners.add(lease.owner_id)
        if active_owners & released_owners:
            raise LedgerError("An owner cannot be active after release")
        limits = snapshot.capacity_limits()
        for key, amount in snapshot.usage().items():
            capacity = limits.get(key)
            if capacity is None or not 0 <= amount <= capacity:
                raise LedgerError(f"Ledger invariant violated for {key}: {amount} against {capacity}")

    @staticmethod
    def _validate_claim_structure(lease: AllocationLease, snapshot: ResourceSnapshot) -> None:
        amounts = {claim.key: claim.amount for claim in lease.claims}
        slots = {(key.node_id, key.domain_id) for key in amounts if key.kind == ResourceKind.GPU_SLOT}
        vram = {(key.node_id, key.domain_id) for key in amounts if key.kind == ResourceKind.VRAM}
        if not slots or slots != vram:
            raise LedgerError("An active training lease needs GPU ownership and VRAM for the same cards")
        host_kinds = (ResourceKind.CPU, ResourceKind.HOST_RAM)
        if any(ResourceKey(kind, node) not in amounts for node, _ in slots for kind in host_kinds):
            raise LedgerError("An active training lease needs both host resources at each GPU node")
        pools = {ResourceKey(ResourceKind.PARENT_CPU_BUDGET,node.node_id,node.parent_cpu_budget.domain_id)
                 for node in snapshot.nodes if node.parent_cpu_budget and any(n == node.node_id for n, _ in slots)}
        parent_claims = {key for key in amounts if key.kind == ResourceKind.PARENT_CPU_BUDGET}
        if (parent_claims != pools or (pools and len(slots) != 1)
                or any(not 0 < amounts[key] <= 10000 for key in parent_claims)):
            raise LedgerError("An enabled parent CPU budget requires one bound job reservation")
        numa_totals = defaultdict(int)
        for key, amount in amounts.items():
            if key.kind in host_kinds and key.domain_id is not None:
                numa_totals[ResourceKey(key.kind, key.node_id)] += amount
        for node in snapshot.nodes:
            for kind in host_kinds:
                parent = ResourceKey(kind, node.node_id)
                if parent in numa_totals and parent not in amounts:
                    raise LedgerError("A NUMA claim is missing its node-level charge")
                if node.numa_domains and amounts.get(parent, 0) != numa_totals.get(parent, 0):
                    raise LedgerError("NUMA charges do not reconcile with node usage")

    def _record(self, action, outcome, before, owner_id, lease_id, reason, checks=()):
        self._audit.append(AuditEvent(
            len(self._audit) + 1, action, outcome, before, self._state.generation,
            owner_id, lease_id, reason, checks,
        ))

    def _reject(self, action, error, owner_id=None, lease_id=None, checks=()):
        self._record(action, "REJECTED", self._state.generation, owner_id, lease_id, str(error), checks)
        raise error

    def _publish(self, action, lease, checks=()):
        before = self._state.generation
        allocations = tuple(item for item in self._state.allocations if item.lease_id != lease.lease_id)
        proposed = replace(self._state, generation=before + 1, allocations=(*allocations, lease))
        try:
            # All four resource categories are validated together before visibility.
            self._validate_snapshot(proposed)
        except Exception as error:
            self._reject(action, error, lease.owner_id, lease.lease_id, checks)
        self._state = proposed
        self._record(action, "APPLIED", before, lease.owner_id, lease.lease_id, lease.state, checks)
        return lease

    def reserve(self, candidate: AllocationCandidate, expected_generation: int) -> AllocationLease:
        with self._lock:
            owner = candidate.job.job_id
            current = self._state.generation
            if type(expected_generation) is not int or expected_generation != current:
                self._reject("RESERVE", GenerationConflict(
                    f"Expected snapshot {expected_generation}, current snapshot is {current}"
                ), owner)
            try:
                report = check_candidate_feasibility(candidate, self._state)
            except Exception as error:
                self._reject("RESERVE", error, owner)
            if report.status != FeasibilityStatus.PASS:
                self._reject("RESERVE", AdmissionRejected(report), owner, checks=report.checks)
            binding = candidate.requirements.binding
            lease = AllocationLease(
                uuid4().hex, owner, binding.plan_id, binding.placement_id, binding.resource_revision,
                binding.source, current + 1, current + 1, LeaseState.RESERVED, report.claims,
            )
            return self._publish("RESERVE", lease, report.checks)

    def _find(self, action, lease_id):
        for lease in self._state.allocations:
            if lease.lease_id == lease_id:
                return lease
        self._reject(action, LeaseStateError(f"Unknown lease {lease_id}"), lease_id=lease_id)

    def _change(self, action, lease, expected, target, retryable=False):
        if retryable and lease.state == target:
            self._record(action, "IDEMPOTENT", self._state.generation, lease.owner_id,
                         lease.lease_id, f"Lease is already {target}")
            return lease
        if lease.state != expected:
            self._reject(action, LeaseStateError(
                f"Cannot {action.lower()} a {lease.state} lease"
            ), lease.owner_id, lease.lease_id)
        updated = replace(lease, state=target, updated_generation=self._state.generation + 1)
        return self._publish(action, updated)

    def commit(self, lease_id: str) -> AllocationLease:
        with self._lock:
            lease = self._find("COMMIT", lease_id)
            return self._change("COMMIT", lease, LeaseState.RESERVED, LeaseState.COMMITTED, retryable=True)

    def rollback(self, lease_id: str) -> AllocationLease:
        with self._lock:
            lease = self._find("ROLLBACK", lease_id)
            return self._change("ROLLBACK", lease, LeaseState.RESERVED, LeaseState.ROLLED_BACK, retryable=True)

    def release(self, owner_id: str) -> AllocationLease:
        with self._lock:
            for lease in self._state.allocations:
                if lease.owner_id == owner_id and lease.state == LeaseState.COMMITTED:
                    return self._change("RELEASE", lease, LeaseState.COMMITTED, LeaseState.RELEASED)
            self._reject("RELEASE", LeaseStateError(
                f"Owner {owner_id!r} has no committed lease"
            ), owner_id)
