"""Incrementally evaluate bounded demand alternatives, including exchangeable GPU slots."""
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256

from hera.ledger.indexed import ResourceStateSummary
from hera.placement import JointPlacementOptimizer
from hera.resources import FeasibilityStatus, ResourceKey, ResourceKind
from hera.resources.feasibility import resolve_candidate_constraints
from hera.resources.gpu_equivalence import gpu_class
from hera.scheduler.fragmentation import FragmentationObservation


PASS, FAIL, UNKNOWN = FeasibilityStatus.PASS, FeasibilityStatus.FAIL, FeasibilityStatus.UNKNOWN


@dataclass(frozen=True, slots=True)
class DemandSignature:
    static_status: FeasibilityStatus
    claims: tuple
    gpu_classes: frozenset = frozenset()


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
    def __init__(self, state, pool, capacity):
        self.state = state
        self.pool = tuple(pool)
        if len({probe.label for probe in self.pool}) != len(self.pool):
            raise ValueError("Unique demand labels required")
        self.cache = FragmentationCache(capacity)
        self.owners = frozenset(o.allocation.job.job_id for d in self.pool for o in d.alternatives)
        if any(state.leases_for(owner) for owner in self.owners):
            raise ValueError("Demand probes require an independent owner namespace")
        self.generation = state.generation
        identity = [(d.label, d.weight, tuple(o.candidate_id for o in d.alternatives),
                     sorted(d.equivalent_candidate_ids), sorted(d.coverage_gaps)) for d in self.pool]
        self.version = sha256(repr(identity).encode()).hexdigest()
        self.by_resource = defaultdict(set)
        self.by_sku = defaultdict(set)
        self.by_alternative = defaultdict(set)
        self.signatures = []
        self.members = []
        self.status = []
        self.probe_status = []
        self.counts = []
        self.coverage = {}
        self.coverage_incomplete = []
        self.checked = 0
        self.unknown_groups = 0
        self.known_weight = 0.0
        self.blocked_weight = 0.0
        self.last_loss_reason = None

        self.slot_classes = {}
        self.slot_free = {}
        self.class_free = Counter()
        if any(d.equivalent_candidate_ids for d in self.pool):
            for node in state.nodes:
                for card in node.gpus:
                    shape = gpu_class(card)
                    if shape is None:
                        continue
                    slot = ResourceKey(ResourceKind.GPU_SLOT, node.node_id, card.gpu_id)
                    group = (node.node_id, shape)
                    self.slot_classes[slot] = group
                    self.slot_free[slot] = state.free(slot)
                    self.class_free[group] += self.slot_free[slot]
        empty = ResourceStateSummary(replace(state.inventory, allocations=()))
        canonical = {}
        groups = {}
        for probe in self.pool:
            alternative_ids = set()
            gaps = set(probe.coverage_gaps)
            for option in probe.alternatives:
                allocation = option.allocation
                for sku in allocation.plan.gpu.skus:
                    self.by_sku[sku].add(probe.label)
                flat = resolve_candidate_constraints(allocation, empty)
                static_status = JointPlacementOptimizer.evaluate(allocation, empty).status
                signature = DemandSignature(static_status, flat.resource_claims())
                if option.candidate_id in probe.equivalent_candidate_ids:
                    if signature.static_status == PASS:
                        signature = self._compress(signature)
                    elif signature.static_status == UNKNOWN:
                        gaps.add("UNPROVEN_GPU_EQUIVALENCE")
                if signature not in canonical:
                    index = len(self.signatures)
                    canonical[signature] = index
                    self.signatures.append(signature)
                    self.status.append(self._evaluate(signature, {}))
                    if signature.static_status != FAIL:
                        for claim in signature.claims:
                            if claim.amount:
                                self.by_resource[claim.key].add(index)
                        for group, _ in signature.gpu_classes:
                            self.by_resource[group].add(index)
                alternative_ids.add(canonical[signature])
            self.coverage[probe.label] = tuple(sorted(gaps))
            groups.setdefault((tuple(sorted(alternative_ids)), bool(gaps)), []).append((probe.label, probe.weight))
        for (ids, incomplete), members in groups.items():
            group = len(self.members)
            self.members.append((tuple(members), sum(weight for _, weight in members)))
            self.coverage_incomplete.append(incomplete)
            for alternative in ids:
                self.by_alternative[alternative].add(group)
            counts = Counter(self.status[i] for i in ids)
            self.counts.append(counts)
            result = self._reduce(counts, incomplete)
            self.probe_status.append(result)
            self._weight(result, self.members[group][1])

    def _compress(self, signature):
        """Replace only proven exclusive-device claims, preserving host and link claims."""
        selected = {claim.key: self.slot_classes[claim.key] for claim in signature.claims
                    if claim.key in self.slot_classes and claim.amount == 1}
        vram = {ResourceKey(ResourceKind.VRAM, slot.node_id, slot.domain_id) for slot in selected}
        remaining = tuple(claim for claim in signature.claims if claim.key not in selected and claim.key not in vram)
        return DemandSignature(signature.static_status, remaining, frozenset(Counter(selected.values()).items()))

    def _evaluate(self, signature, delta):
        self.checked += 1
        if signature.static_status == FAIL:
            return FAIL
        unknown = signature.static_status == UNKNOWN
        for claim in signature.claims:
            amount = self.state.free(claim.key)
            if amount is None:
                unknown = True
            elif claim.amount > amount - delta.get(claim.key, 0):
                return FAIL
        for group, count in signature.gpu_classes:
            if count > self.class_free[group] - delta.get(group, 0):
                return FAIL
        return UNKNOWN if unknown else PASS

    @staticmethod
    def _reduce(counts, incomplete):
        return PASS if counts[PASS] else UNKNOWN if incomplete or counts[UNKNOWN] else FAIL

    def _weight(self, status, weight):
        if status == UNKNOWN:
            self.unknown_groups += 1 if weight > 0 else -1
        else:
            self.known_weight += weight
        if status == FAIL:
            self.blocked_weight += weight

    def _affected(self, keys, limit=None):
        result = set()
        for key in keys:
            for dependency in (key, self.slot_classes.get(key)):
                for alternative in self.by_resource.get(dependency, ()):
                    result.add(alternative)
                    if limit is not None and len(result) > limit:
                        return None
        return result

    def sync(self, limit=None):
        if self.generation == self.state.generation:
            return 0
        keys = self.state.changed_since(self.generation)
        affected = self._affected(keys, limit)
        if affected is None:
            return None
        for slot in keys & self.slot_classes.keys():
            free = self.state.free(slot)
            self.class_free[self.slot_classes[slot]] += free - self.slot_free[slot]
            self.slot_free[slot] = free
        changed_groups = set()
        for alternative in affected:
            previous = self.status[alternative]
            after = self._evaluate(self.signatures[alternative], {})
            if after == previous:
                continue
            self.status[alternative] = after
            for group in self.by_alternative[alternative]:
                self.counts[group][previous] -= 1
                self.counts[group][after] += 1
                changed_groups.add(group)
        for group in changed_groups:
            weight = self.members[group][1]
            self._weight(self.probe_status[group], -weight)
            self.probe_status[group] = self._reduce(self.counts[group], self.coverage_incomplete[group])
            self._weight(self.probe_status[group], weight)
        self.generation = self.state.generation
        return len(affected)

    def observe(self):
        self.sync()
        status_by_label = {label: status for status, (members, _) in zip(self.probe_status, self.members, strict=True)
                           for label, _ in members}
        labels = defaultdict(list)
        for probe in self.pool:
            labels[status_by_label[probe.label]].append(probe.label)
        score = self.blocked_weight / self.known_weight if self.known_weight else None
        return FragmentationObservation(score, tuple(labels[PASS]), tuple(labels[FAIL]), tuple(labels[UNKNOWN]),
                                        sum(w for _, w in self.members), self.known_weight)

    def marginal_loss(self, instance, claims, max_alternatives):
        if instance.allocation.job.job_id in self.owners:
            raise ValueError("A real reservation cannot reuse a demand-probe owner ID")
        self.last_loss_reason = None
        synced = self.sync(max_alternatives)
        if synced is None:
            self.last_loss_reason = "DEMAND_SYNC_LIMIT"
            return None, 0
        key = (self.generation, instance.template.fingerprint, self.version,
               instance.allocation.placement.placement_id, self.state.topology_revision, tuple(claims))
        known = self.cache.get(key)
        if known is not None:
            score, self.last_loss_reason = known
            return score, synced
        if self.blocked_weight == self.known_weight:
            if self.unknown_groups:
                self.last_loss_reason = "DEMAND_COVERAGE_UNKNOWN"
                return None, synced
            return 0.0, synced
        delta = {claim.key: claim.amount for claim in claims if claim.amount}
        remaining = None if max_alternatives is None else max_alternatives - synced
        affected = self._affected(delta, remaining)
        if affected is None:
            self.last_loss_reason = "FRAGMENTATION_ALTERNATIVES"
            return None, synced
        for slot in delta.keys() & self.slot_classes.keys():
            group = self.slot_classes[slot]
            delta[group] = delta.get(group, 0) + delta[slot]
        changed = {}
        for alternative in affected:
            old = self.status[alternative]
            new = self._evaluate(self.signatures[alternative], delta)
            if old == new:
                continue
            for group in self.by_alternative[alternative]:
                if self.probe_status[group] == PASS:
                    counts = changed.setdefault(group, self.counts[group].copy())
                    counts[old] -= 1
                    counts[new] += 1
        after = {group: self._reduce(counts, self.coverage_incomplete[group]) for group, counts in changed.items()}
        if UNKNOWN in after.values():
            self.last_loss_reason = "DEMAND_COVERAGE_UNKNOWN"
            score = None
        else:
            lost = sum(self.members[group][1] for group, status in after.items() if status == FAIL)
            score = lost / self.known_weight
        self.cache.put(key, (score, self.last_loss_reason))
        return score, synced + len(affected)
