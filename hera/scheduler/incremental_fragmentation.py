"""Exact affected-resource fragmentation for fixed, explicit demand alternatives."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256

from hera.ledger.indexed import ResourceStateSummary
from hera.placement import JointPlacementOptimizer
from hera.resources import FeasibilityStatus
from hera.resources.feasibility import resolve_candidate_constraints
from hera.scheduler.fragmentation import FragmentationObservation


PASS,FAIL,UNKNOWN=FeasibilityStatus.PASS,FeasibilityStatus.FAIL,FeasibilityStatus.UNKNOWN


@dataclass(frozen=True, slots=True)
class DemandSignature:
    static_status: FeasibilityStatus
    claims: tuple


class FragmentationCache:
    def __init__(self,capacity):
        self.capacity=capacity
        self.values=OrderedDict()
        self.hits=self.misses=0

    def get(self,key):
        if key not in self.values:
            self.misses+=1
            return None
        self.hits+=1
        self.values.move_to_end(key)
        return self.values[key]

    def put(self,key,value):
        if not self.capacity:
            return
        self.values[key]=value
        self.values.move_to_end(key)
        if len(self.values)>self.capacity:
            self.values.popitem(last=False)


class DemandIndex:
    def __init__(self,state,pool,capacity):
        self.state=state
        self.pool=tuple(pool)
        if len({d.label for d in self.pool})!=len(self.pool):
            raise ValueError("Unique demand labels required")
        self.cache=FragmentationCache(capacity)
        self.owners=frozenset(o.allocation.job.job_id for d in self.pool for o in d.alternatives)
        if any(state.leases_for(owner) for owner in self.owners):
            raise ValueError("Demand probes require an independent owner namespace")
        self.generation=state.generation
        self.version=sha256(repr([(d.label,d.weight,tuple(o.candidate_id for o in d.alternatives)) for d in self.pool]).encode()).hexdigest()
        self.by_resource=defaultdict(set)
        self.by_sku=defaultdict(set)
        self.by_alternative=defaultdict(set)
        self.signatures=[]
        self.members=[]
        self.status=[]
        self.probe_status=[]
        self.counts=[]
        self.checked=0
        self.known_weight=0.
        self.blocked_weight=0.
        empty=ResourceStateSummary(replace(state.inventory,allocations=()))
        canonical={}
        groups={}
        for probe in self.pool:
            alternative_ids=set()
            for option in probe.alternatives:
                allocation=option.allocation
                for sku in allocation.plan.gpu.skus:
                    self.by_sku[sku].add(probe.label)
                flat=resolve_candidate_constraints(allocation,empty)
                static=JointPlacementOptimizer.evaluate(allocation,empty).status
                signature=DemandSignature(static,flat.resource_claims())
                if signature not in canonical:
                    index=len(self.signatures)
                    canonical[signature]=index
                    self.signatures.append(signature)
                    self.status.append(self._evaluate(signature,{}))
                    if static!=FAIL:
                        for claim in signature.claims:
                            if claim.amount:
                                self.by_resource[claim.key].add(index)
                alternative_ids.add(canonical[signature])
            ids=tuple(sorted(alternative_ids))
            groups.setdefault(ids,[]).append((probe.label,probe.weight))
        for ids,members in groups.items():
            group=len(self.members)
            self.members.append((tuple(members),sum(weight for _,weight in members)))
            for alternative in ids:
                self.by_alternative[alternative].add(group)
            counts=Counter(self.status[i] for i in ids)
            self.counts.append(counts)
            result=self._reduce(counts)
            self.probe_status.append(result)
            self._weight(result,self.members[group][1])

    def _evaluate(self,signature,delta):
        self.checked+=1
        if signature.static_status==FAIL:
            return FAIL
        unknown=signature.static_status==UNKNOWN
        for claim in signature.claims:
            amount=self.state.free(claim.key)
            if amount is None:
                unknown=True
            elif claim.amount>amount-delta.get(claim.key,0):
                return FAIL
        return UNKNOWN if unknown else PASS

    @staticmethod
    def _reduce(counts):
        return PASS if counts[PASS] else UNKNOWN if counts[UNKNOWN] else FAIL

    def _weight(self,status,weight):
        if status!=UNKNOWN:
            self.known_weight+=weight
        if status==FAIL:
            self.blocked_weight+=weight

    def _affected(self,keys,limit=None):
        result=set()
        for key in keys:
            for alternative in self.by_resource.get(key,()):
                result.add(alternative)
                if limit is not None and len(result)>limit:
                    return None
        return result

    def sync(self):
        if self.generation==self.state.generation:
            return
        affected=self._affected(self.state.changed_since(self.generation))
        changed_groups=set()
        for alternative in affected:
            previous=self.status[alternative]
            after=self._evaluate(self.signatures[alternative],{})
            if after==previous:
                continue
            self.status[alternative]=after
            for group in self.by_alternative[alternative]:
                self.counts[group][previous]-=1
                self.counts[group][after]+=1
                changed_groups.add(group)
        for group in changed_groups:
            weight=self.members[group][1]
            self._weight(self.probe_status[group],-weight)
            self.probe_status[group]=self._reduce(self.counts[group])
            self._weight(self.probe_status[group],weight)
        self.generation=self.state.generation

    def observe(self):
        self.sync()
        status_by_label={label:status for status,(members,_) in zip(self.probe_status,self.members,strict=True)
                         for label,_ in members}
        labels=defaultdict(list)
        for probe in self.pool:
            labels[status_by_label[probe.label]].append(probe.label)
        score=self.blocked_weight/self.known_weight if self.known_weight else None
        return FragmentationObservation(score,tuple(labels[PASS]),tuple(labels[FAIL]),
                                        tuple(labels[UNKNOWN]),sum(w for _,w in self.members),self.known_weight)

    def marginal_loss(self,instance,claims,max_alternatives):
        self.sync()
        if instance.allocation.job.job_id in self.owners:
            raise ValueError("A real reservation cannot reuse a demand-probe owner ID")
        key=(self.generation,instance.template.fingerprint,self.version,instance.allocation.placement.placement_id,
             self.state.topology_revision,tuple(claims))
        known=self.cache.get(key)
        if known is not None:
            return known,0
        if not self.known_weight or self.blocked_weight==self.known_weight:
            return 0.,0
        delta={c.key:c.amount for c in claims if c.amount}
        affected=self._affected(delta,max_alternatives)
        if affected is None:
            return None,0
        changed={}
        for alternative in affected:
            old=self.status[alternative]
            new=self._evaluate(self.signatures[alternative],delta)
            if old==new:
                continue
            for group in self.by_alternative[alternative]:
                if self.probe_status[group]==PASS:
                    counts=changed.setdefault(group,self.counts[group].copy())
                    counts[old]-=1
                    counts[new]+=1
        lost=sum(self.members[group][1] for group,after in changed.items() if self._reduce(after)==FAIL)
        score=lost/self.known_weight
        self.cache.put(key,score)
        return score,len(affected)
