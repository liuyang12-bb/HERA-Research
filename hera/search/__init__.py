"""Budgeted, accountable search over the indexed placement and hard admission paths."""

from collections import Counter, OrderedDict
from bisect import insort
from dataclasses import dataclass
from time import perf_counter_ns

from hera.catalog import CandidateInstance
from hera.models import AllocationCandidate
from hera.placement import JointPlacementOptimizer
from hera.resources import FeasibilityStatus, ResourceKind

from .completion import footprint
from .placement import PlacementAudit, placements


class CandidateCache:
    """Reuse immutable placement-bound parts of rank-scoped templates."""

    def __init__(self,entries):
        self.entries=entries
        self.data=OrderedDict()
        self.hits=self.misses=0

    def bind(self,plan,placement,job,state):
        key=(state.topology_revision,plan.fingerprint,placement.links,
             tuple((role,node,tuple(g.gpu_id for g in devices)) for role,node,devices in placement.assignments))
        if self.entries and key in self.data:
            self.hits+=1
            self.data.move_to_end(key)
            physical,requirements=self.data[key]
            if job.workload.key!=plan.plan.workload.key:
                raise ValueError("Job workload is different from its cached plan evidence")
            return CandidateInstance(plan,AllocationCandidate(job,plan.plan,physical,requirements),state.generation)
        self.misses+=1
        candidate=plan.bind(job,placement.bind(plan,state),state)
        if candidate is not None and self.entries:
            self.data[key]=(candidate.allocation.placement,candidate.allocation.requirements)
            self.data.move_to_end(key)
            if len(self.data)>self.entries:
                self.data.popitem(last=False)
        return candidate


class FeasibilityCache:
    def __init__(self,entries):
        self.entries=entries
        self.generation=None
        self.state=None
        self.data=OrderedDict()
        self.hits=self.misses=0

    def evaluate(self,instance,state):
        allocated=instance.allocation
        if state.generation!=self.generation or state is not self.state:
            self.data.clear()
            self.generation=state.generation
            self.state=state
        # Rank-scoped envelopes are owner independent except for the ledger's owner constraint.
        key=(instance.template.fingerprint,allocated.placement.placement_id,state.topology_revision,state.generation)
        reusable=self.entries and not state.leases_for(allocated.job.job_id)
        if reusable and key in self.data:
            self.hits+=1
            self.data.move_to_end(key)
            return self.data[key]
        self.misses+=1
        result=JointPlacementOptimizer.evaluate(allocated,state)
        if reusable:
            self.data[key]=result
            if len(self.data)>self.entries:
                self.data.popitem(last=False)
        return result


@dataclass(frozen=True, slots=True)
class SearchResult:
    selected: object | None
    status: str
    complete: bool
    audit: dict
    evaluations: tuple


@dataclass(frozen=True, slots=True)
class Finalist:
    instance: CandidateInstance
    claims: tuple
    rank: tuple

    @property
    def key(self):
        return self.rank[2:]


class AnytimeSearch:
    def __init__(self,catalog,nodes,fragmentation,settings):
        self.catalog=catalog
        self.nodes=nodes
        self.fragmentation=fragmentation
        self.config=settings
        entries=settings.cache_entries if settings.use_feasibility_cache else 0
        self.cache=FeasibilityCache(entries)
        self.bound=CandidateCache(entries)

    def _score_terms(self, instance, report, fastest, placement_loss):
        progress = fastest / instance.iteration_seconds
        result = progress
        costs = {ResourceKind.CPU: 0., ResourceKind.HOST_RAM: 0.}
        state=self.nodes.state
        for claim in report.claims:
            kind=claim.key.kind
            if kind == ResourceKind.PARENT_CPU_BUDGET:
                kind = ResourceKind.CPU
            elif (kind not in (ResourceKind.CPU, ResourceKind.HOST_RAM) or claim.key.domain_id is not None
                  or (kind == ResourceKind.CPU and instance.allocation.requirements.parent_cpu_budget is not None)):
                continue
            if len(self.nodes.free_cards[claim.key.node_id])<2:
                continue
            cap=state.capacity_limits()[claim.key]
            if cap and state.free(claim.key)<2*claim.amount:
                cost = claim.amount / cap * (self.config.cpu_cost if kind == ResourceKind.CPU else self.config.ram_cost)
                result -= cost
                costs[kind] += cost
        fragment = self.config.fragmentation_cost * placement_loss
        return result - fragment, progress, costs[ResourceKind.CPU], costs[ResourceKind.HOST_RAM], fragment

    def _score(self, instance, report, fastest, placement_loss):
        return self._score_terms(instance, report, fastest, placement_loss)[0]

    def search(self,job,manager,*,retry_offset=0,sample_limit=0,compare=None,retain_outcomes=True,job_budget=None):
        budget=manager.start_job() if job_budget is None else job_budget
        if budget.manager is not manager:
            raise ValueError("Search budget belongs to another round")
        cfg=self.config
        state=self.nodes.state
        start_time=perf_counter_ns()
        lookup_started=perf_counter_ns()
        all_plans=self.catalog.for_job(job,pareto=cfg.pareto)
        lookup_ns=perf_counter_ns()-lookup_started
        plans=all_plans[:cfg.max_plans_per_workload]
        omitted_plans=len(all_plans)-len(plans)
        if omitted_plans:
            budget.reasons.add("TOP_K_PLANS")
        known=[p.seconds for p in plans if p.seconds is not None]
        fastest=min(known,default=None)
        chosen=None
        best=None
        evaluations=[]
        sample = []
        sample_order = 0
        by_time = []
        legacy_finalist = cheap_finalist = None
        cheapest = None
        comparison = {}
        gate_rejections=Counter()
        audits=[]
        feasible=checked_unknown=0
        fragment_calls=fragment_limited=fragment_ns=feasible_ns=ranking_ns=0
        calls=0
        first_ready=None
        streams=[]
        for plan in plans:
            audit=PlacementAudit()
            audits.append(audit)
            streams.append((plan,placements(plan,self.nodes,budget,audit,retry_offset=retry_offset)))
        # Round robin keeps fallback work accessible even if the fastest plan has many placements.
        while streams and budget.available():
            following=[]
            for plan,stream in streams:
                if not budget.available():
                    break
                placement=next(stream,None)
                if placement is None:
                    continue
                following.append((plan,stream))
                instance=self.bound.bind(plan,placement,job,state)
                if instance is None:
                    continue
                budget.consume()
                t=perf_counter_ns()
                report=self.cache.evaluate(instance,state)
                feasible_ns+=perf_counter_ns()-t
                calls+=1
                if retain_outcomes:
                    evaluations.append((plan.fingerprint,instance.allocation.placement.placement_id,report.status))
                if report.status==FeasibilityStatus.UNKNOWN or instance.iteration_seconds is None:
                    checked_unknown+=1
                if report.status!=FeasibilityStatus.PASS:
                    gate_rejections.update(check.subject.split("/",1)[0] if check.code == "CAPACITY_EXCEEDED"
                                           else check.code for check in report.checks if check.status != FeasibilityStatus.PASS)
                if report.status!=FeasibilityStatus.PASS or fastest is None or instance.iteration_seconds is None:
                    continue
                feasible+=1
                if first_ready is None:
                    first_ready=perf_counter_ns()-start_time
                loss=0.
                raw_loss = None
                probe_status = 'NOT_EVALUATED'
                if self.fragmentation is not None and (cfg.fragmentation_cost or sample_limit):
                    t=perf_counter_ns()
                    loss,n=self.fragmentation.marginal_loss(instance,report.claims,manager.fragmentation_remaining())
                    manager.fragmentation_checked+=n
                    fragment_calls+=1
                    fragment_ns+=perf_counter_ns()-t
                    raw_loss = loss
                    probe_status = 'KNOWN' if loss is not None else (
                        getattr(self.fragmentation, "last_loss_reason", None) or 'UNRESOLVED')
                    if loss is None and cfg.fragmentation_cost:
                        fragment_limited+=1
                        budget.reasons.add(getattr(self.fragmentation,"last_loss_reason",None)
                                           or "FRAGMENTATION_ALTERNATIVES")
                    if loss is None or not cfg.fragmentation_cost:
                        loss=1. if cfg.fragmentation_cost else 0. # Legacy conservative bound.
                t=perf_counter_ns()
                score, progress, cpu, ram, fragment = self._score_terms(instance, report, fastest, loss)
                rank=(-score,instance.iteration_seconds,
                      tuple((n.node_id,tuple(r.gpu_id for r in n.ranks)) for n in instance.allocation.placement.nodes),
                      instance.template.fingerprint)
                improves_legacy = best is None or rank < best
                if improves_legacy:
                    best, chosen = rank, instance
                if compare is not None:
                    finalist = Finalist(instance, report.claims, rank)
                    insort(by_time, finalist, key=lambda item: (item.instance.iteration_seconds, item.rank))
                    if len(by_time) > 2:
                        by_time.pop()
                    if improves_legacy:
                        legacy_finalist = finalist
                    resource_rank = (footprint(report.claims), instance.iteration_seconds, rank)
                    if cheapest is None or resource_rank < cheapest:
                        cheapest, cheap_finalist = resource_rank, finalist
                if sample_limit:
                    row = {"plan_id": instance.template.fingerprint, "plan": instance.template.plan.strategy,
                           "placement": rank[2], "step_s": instance.iteration_seconds,
                           "execution_s": instance.iteration_seconds * job.remaining_optimizer_steps,
                           "remaining_steps": job.remaining_optimizer_steps, "performance_term": progress,
                           "cpu_term": cpu, "ram_term": ram, "fragmentation_term": fragment,
                           "probe_loss": raw_loss, "probe_status": probe_status, "legacy_score": score}
                    insort(sample, (rank, sample_order, row))
                    sample_order += 1
                    if len(sample) > sample_limit:
                        sample.pop()
                ranking_ns+=perf_counter_ns()-t
            streams=following
        if compare is not None and legacy_finalist is not None:
            t = perf_counter_ns()
            finalists = (by_time[0], legacy_finalist, cheap_finalist, *by_time[1:])
            finalist, details, work = compare(finalists, budget, state)
            chosen = finalist.instance
            comparison = {"completion": details, "shadow_checks": work.static + work.dynamic,
                          "shadow_static_checks": work.static, "shadow_capacity_checks": work.dynamic,
                          "shadow_static_requests": work.static_requests,
                          "shadow_static_cache_hits": work.static_cache_hits,
                          "shadow_static_placement_visits": work.static_placement_visits,
                          "shadow_dynamic_visits": work.dynamic_visits,
                          "shadow_dynamic_failure_hits": work.dynamic_failure_hits,
                          "prediction_events": work.events, "completion_ns": perf_counter_ns() - t}
        for row in audits:
            budget.reasons.update(row.truncation)
        complete=not budget.reasons and not streams
        # Bounds count concrete alternatives, including interchangeable GPU mappings.
        # A missing plan/partially queried placement stream precludes a finite informative bound.
        left=(None if omitted_plans or any(a.all_nodes==0 for a in audits) else
              max(0,sum(a.upper_bound for a in audits)-sum(a.yielded for a in audits)))
        status=("FEASIBLE" if chosen is not None else "SEARCH_INCOMPLETE" if not complete else
                "UNKNOWN" if checked_unknown else "NO_FEASIBLE_PLACEMENT")
        return SearchResult(chosen,status,complete,{
            "plans_available":len(all_plans),"plans_omitted":omitted_plans,"feasible":feasible,
            "evaluated_gate_rejections":dict(sorted(gate_rejections.items())), "feasibility_calls":calls,"node_candidates":sum(a.possible_nodes for a in audits),
            "nodes_retained":sum(a.selected_nodes for a in audits),"nodes_unknown":sum(a.unknown_nodes for a in audits),
            "placement_branches":sum(a.explored_branches for a in audits),
            "branch_prunes":sum(a.pruned_branches for a in audits),"dropped_node_sample":[n for a in audits for n in a.dropped_shapes],
            "unknown":checked_unknown,"fragmentation_calls":fragment_calls,"fragmentation_limited":fragment_limited,
            "limits":sorted(budget.reasons),"concrete_unexplored_upper_bound":left,
            "first_feasible_ns":first_ready,"generation":state.generation,"score_lower_bound":None if best is None else -best[0],
            **({"score_sample": [row for _, _, row in sample], "sample_total_pass": feasible} if sample_limit else {}),
            **comparison, "profile_lookup_ns":lookup_ns,"node_search_ns":sum(a.filtering_ns for a in audits),
            "enumeration_ns":sum(a.enumeration_ns for a in audits),"feasibility_ns":feasible_ns,
            "fragmentation_ns":fragment_ns,"ranking_ns":ranking_ns
        },tuple(evaluations))
