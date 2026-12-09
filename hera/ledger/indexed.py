"""A generation-checked, indexed H2.1 transaction path."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from threading import RLock
from types import MappingProxyType
from uuid import uuid4

from hera.ledger.ledger import AdmissionRejected, AuditEvent, GenerationConflict, LedgerError, LeaseStateError, NodeResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.resources import AllocationLease, FeasibilityStatus, LeaseState, ResourceKind, ResourceSnapshot


class ResourceStateSummary:
    """Read under the owning ledger's lock. Trial demands use a separate claims delta."""

    def __init__(self, snapshot):
        self.inventory = snapshot
        self.generation = snapshot.generation
        self.topology_revision = snapshot.topology_revision
        self.nodes, self.links = snapshot.nodes, snapshot.links
        self.resource_maps = tuple(MappingProxyType(m) for m in (
            {n.node_id:n for n in self.nodes},
            {g.gpu_id:(n.node_id,g) for n in self.nodes for g in n.gpus},
            {link.link_id:link for link in self.links},
        ))
        self._limits = MappingProxyType(snapshot.capacity_limits())
        self._usage = dict(snapshot.usage())
        self._usage_view = MappingProxyType(self._usage)
        self._owners = defaultdict(tuple)
        self._cards = {}
        self._changes = []
        for lease in snapshot.allocations:
            self._owners[lease.owner_id] += (lease,)
            if lease.state.active:
                for c in lease.claims:
                    if c.key.kind == ResourceKind.GPU_SLOT:
                        self._cards[c.key.domain_id] = lease.owner_id

    def capacity_limits(self):
        return self._limits

    def usage(self):
        return self._usage_view

    def free(self, key):
        limit = self._limits.get(key)
        return None if limit is None else limit-self._usage.get(key,0)

    def leases_for(self, owner):
        return self._owners.get(owner,())

    def gpu_owner(self, gpu):
        return self._cards.get(gpu)

    def changed_since(self, generation):
        if not self.inventory.generation <= generation <= self.generation:
            raise GenerationConflict("Generation does not belong to this resource state")
        offset = generation-self.inventory.generation
        return frozenset(key for change in self._changes[offset:] for key in change)

    def _apply(self, lease, old, delta):
        change = {}
        for claim in lease.claims if delta else ():
            amount = self._usage.get(claim.key,0)+delta*claim.amount
            maximum = self._limits.get(claim.key)
            if maximum is None or not 0 <= amount <= maximum:
                raise LedgerError(f"Invalid atomic change for {claim.key}")
            if claim.key.kind==ResourceKind.GPU_SLOT and claim.amount!=1:
                raise LedgerError("A GPU slot must have exactly one owner")
            change[claim.key] = amount
        for key,amount in change.items():
            if amount:
                self._usage[key] = amount
            else:
                self._usage.pop(key,None)
            if key.kind==ResourceKind.GPU_SLOT:
                if amount:
                    self._cards[key.domain_id] = lease.owner_id
                else:
                    self._cards.pop(key.domain_id,None)
        old_owner_leases=self._owners[lease.owner_id]
        self._owners[lease.owner_id]=tuple(x for x in old_owner_leases if x is not old)+(lease,)
        self.generation=lease.updated_generation
        self._changes.append(tuple(change))


class IndexedResourceLedger:
    """Reuse the hard checker and publish only affected keys under one lock."""

    def __init__(self, initial):
        NodeResourceLedger._validate_snapshot(initial)
        self._lock = RLock()
        self._state = ResourceStateSummary(initial)
        self._leases = {lease.lease_id:lease for lease in initial.allocations}
        self._audit = []

    @contextmanager
    def read(self):
        with self._lock:
            yield self._state

    def snapshot(self):
        with self._lock:
            state=self._state
            return ResourceSnapshot(state.generation,state.topology_revision,state.nodes,state.links,
                                    tuple(self._leases.values()),state.inventory.version)

    def validate(self):
        with self._lock:
            snapshot=self.snapshot()
            NodeResourceLedger._validate_snapshot(snapshot)
            if snapshot.usage()!=self._state.usage():
                raise LedgerError("Indexed usage diverges from active leases")

    def replace_idle_inventory(self,inventory,expected_generation,*,prepare=None):
        """Publish an independently validated topology revision while no device is in use."""
        with self._lock:
            if expected_generation!=self._state.generation:
                raise GenerationConflict("Inventory replacement used a stale generation")
            if inventory.allocations or any(lease.state.active for lease in self._leases.values()):
                raise LedgerError("Inventory replacement requires an idle ledger and an unallocated inventory")
            if inventory.topology_revision==self._state.topology_revision:
                raise LedgerError("Inventory replacement must advance the topology revision")
            generation=self._state.generation+1
            replacement=replace(inventory,generation=generation,allocations=tuple(self._leases.values()))
            NodeResourceLedger._validate_snapshot(replacement)
            candidate=ResourceStateSummary(replacement)
            prepared=prepare(candidate) if prepare is not None else None
            self._state=candidate
            self._log("REPLACE_INVENTORY","APPLIED",generation-1)
            return prepared

    def audit_log(self):
        with self._lock:
            return tuple(self._audit)

    def _log(self, action, outcome, before, lease=None, error="", owner=None, checks=()):
        self._audit.append(AuditEvent(len(self._audit)+1,action,outcome,before,self._state.generation,
                                      lease.owner_id if lease else owner,lease.lease_id if lease else None,error,checks))

    def _publish(self, action, lease, old, delta, checks=()):
        before=self._state.generation
        try:
            self._state._apply(lease,old,delta)
        except LedgerError as err:
            self._log(action,"REJECTED",before,lease,str(err),checks=checks)
            raise
        self._leases[lease.lease_id]=lease
        self._log(action,"APPLIED",before,lease,checks=checks)
        return lease

    def reserve(self, candidate, expected_generation):
        with self._lock:
            state=self._state
            if type(expected_generation) is not int or expected_generation!=state.generation:
                self._log("RESERVE","REJECTED",state.generation,error="GENERATION_CONFLICT",owner=candidate.job.job_id)
                raise GenerationConflict(f"Expected {expected_generation}, current {state.generation}")
            report=JointPlacementOptimizer.evaluate(candidate,state)
            if report.status!=FeasibilityStatus.PASS:
                self._log("RESERVE","REJECTED",state.generation,error=report.status,owner=candidate.job.job_id,checks=report.checks)
                raise AdmissionRejected(report)
            bound=candidate.requirements.binding
            version=state.generation+1
            lease=AllocationLease(uuid4().hex,candidate.job.job_id,bound.plan_id,bound.placement_id,bound.resource_revision,
                                  bound.source,version,version,LeaseState.RESERVED,report.claims)
            return self._publish("RESERVE",lease,None,1,report.checks)

    def _change(self, lease, action, before, after, delta):
        if lease.state==after:
            self._log(action,"IDEMPOTENT",self._state.generation,lease)
            return lease
        if lease.state!=before:
            self._log(action,"REJECTED",self._state.generation,lease,"LEASE_STATE")
            raise LeaseStateError(f"{action} requires {before}")
        updated=replace(lease,state=after,updated_generation=self._state.generation+1)
        return self._publish(action,updated,lease,delta)

    def commit(self, lease_id):
        with self._lock:
            return self._change(self._lookup(lease_id),"COMMIT",LeaseState.RESERVED,LeaseState.COMMITTED,0)

    def rollback(self, lease_id):
        with self._lock:
            return self._change(self._lookup(lease_id),"ROLLBACK",LeaseState.RESERVED,LeaseState.ROLLED_BACK,-1)

    def _lookup(self, lease_id):
        if lease_id not in self._leases:
            raise LeaseStateError(f"Unknown lease {lease_id}")
        return self._leases[lease_id]

    def reserve_and_commit(self, candidate, expected_generation):
        with self._lock:
            lease=self.reserve(candidate,expected_generation)
            try:
                return self.commit(lease.lease_id)
            except Exception:
                self.rollback(lease.lease_id)
                raise

    def release(self, owner):
        with self._lock:
            lease=next((l for l in self._state.leases_for(owner) if l.state in (LeaseState.COMMITTED,LeaseState.RELEASED)),None)
            if lease is None:
                raise LeaseStateError(f"No committed lease for {owner}")
            return self._change(lease,"RELEASE",LeaseState.COMMITTED,LeaseState.RELEASED,-1)
