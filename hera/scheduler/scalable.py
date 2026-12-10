"""CPU-only event replay of the bounded scheduler on the unchanged resource gate."""

from collections import Counter
from dataclasses import dataclass, replace
import heapq
from itertools import count, islice
from statistics import mean
from time import perf_counter_ns, process_time_ns

from hera.index import NodeResourceIndex
from hera.ledger.indexed import IndexedResourceLedger
from hera.ledger.ledger import LedgerError
from hera.resources import ResourceKind
from hera.scheduler.frontier import OrderedFrontier
from hera.scheduler.indexed_queue import IndexedJobQueue
from hera.scheduler.incremental_fragmentation import DemandIndex
from hera.search import AnytimeSearch
from hera.search.budget import SearchBudgetManager
from hera.search.completion import CompletionLimits, CompletionObjective, ReleasePrediction
from hera.search.queue_aware import QueueAwareLimits, QueueAwarePlanSelector


LEGACY = "legacy"
NO_FRAGMENTATION = "no-fragmentation"
COMPLETION_NO_FRAGMENTATION = "completion-no-fragmentation"
QUEUE_AWARE = "queue-aware"
LIGHTWEIGHT_POLICIES = frozenset((NO_FRAGMENTATION, COMPLETION_NO_FRAGMENTATION, QUEUE_AWARE))


@dataclass(frozen=True, slots=True)
class Submission:
    timestamp: float
    job: object
    priority: float = 0.


class ScalableScheduler:
    def __init__(self,initial,catalog,pool,settings,*,demand_factory=DemandIndex,decision_sample=None,
                 completion_limits=None,retain_candidate_outcomes=True,policy=None,changed_prediction_limit=0, joint_limits=None):
        if policy not in (None, LEGACY, *LIGHTWEIGHT_POLICIES):
            raise ValueError(f"Unknown scalable policy: {policy}")
        if policy == COMPLETION_NO_FRAGMENTATION:
            completion_limits = completion_limits or CompletionLimits()
        elif policy is not None and completion_limits is not None:
            raise ValueError("This policy does not use completion prediction")
        if type(changed_prediction_limit) is not int or not 0 <= changed_prediction_limit <= 4:
            raise ValueError("Keep at most four changed prediction witnesses")
        self.policy = policy or ("h3.2-completion" if completion_limits else LEGACY)
        self.lightweight = policy in LIGHTWEIGHT_POLICIES
        if self.lightweight:
            settings = replace(settings, fragmentation_cost=0)
        self.changed_prediction_limit = changed_prediction_limit
        self.changed_predictions = 0
        self.ledger=IndexedResourceLedger(initial)
        self.config=settings
        self.catalog=catalog
        self.queue=IndexedJobQueue(catalog,settings.aging_units_per_second,forecast=completion_limits is not None)
        self.completion = self._completion(initial, completion_limits) if completion_limits else None
        if joint_limits is not None and policy != QUEUE_AWARE:
            raise ValueError("Joint limits apply to the queue-aware policy")
        self.joint = QueueAwarePlanSelector(initial, catalog, QueueAwareLimits(**(joint_limits or {}))) if policy == QUEUE_AWARE else None
        self.releases = OrderedFrontier() if completion_limits or self.joint else None
        self.retain_candidate_outcomes = retain_candidate_outcomes
        self.demand_factory=demand_factory
        with self.ledger.read() as state:
            profiles=tuple(t for workload in catalog.full.values() for t in workload)
            self.nodes=NodeResourceIndex(state,profiles)
            self.demands=demand_factory(state,() if self.lightweight else pool,settings.cache_entries)
        self.search=AnytimeSearch(catalog,self.nodes,None if self.lightweight else self.demands,settings)
        self._attempts=Counter()
        self.decision_sample = decision_sample
        self.sample_records = 0
        self.predicted_running = {} if decision_sample else None

    def _completion(self, inventory, limits):
        optimized = self.policy == COMPLETION_NO_FRAGMENTATION
        return CompletionObjective(inventory, self.catalog, limits, deduplicate=optimized,
                                   fallback_status="NO_FRAGMENTATION_FALLBACK" if optimized else "LEGACY_FALLBACK")

    def replace_idle_inventory(self,inventory,expected_generation,pool):
        def prepare(state):
            profiles=tuple(t for plans in self.catalog.full.values() for t in plans)
            nodes=NodeResourceIndex(state,profiles)
            demands=self.demand_factory(state,() if self.lightweight else pool,self.config.cache_entries)
            search=AnytimeSearch(self.catalog,nodes,None if self.lightweight else demands,self.config)
            completion = self._completion(state.inventory, self.completion.limits) if self.completion else None
            joint = (QueueAwarePlanSelector(state.inventory, self.catalog, self.joint.limits) if self.joint else None)
            return nodes,demands,search,completion,joint

        with self.ledger.read():
            self.nodes,self.demands,self.search,self.completion,self.joint=self.ledger.replace_idle_inventory(
                inventory,expected_generation,prepare=prepare)
            self.queue.wake_retries()
            return self.queue.topology_changed()

    def release(self,owner):
        lease=self.ledger.release(owner)
        if self.releases is not None:
            self.releases.discard(owner)
        if self.predicted_running is not None:
            self.predicted_running.pop(owner, None)
        with self.ledger.read() as state:
            nodes,_,links=state.resource_maps
            targets={c.key.node_id for c in lease.claims if c.key.node_id is not None}
            for claim in lease.claims:
                if claim.key.kind==ResourceKind.BANDWIDTH:
                    targets.update(links[claim.key.domain_id].node_ids)
            skus={g.sku for n in targets for g in nodes[n].gpus if g.sku is not None}
        return lease,self.queue.wake_skus(skus)

    def schedule(self,timestamp):
        budget=SearchBudgetManager(self.config)
        started,cpu=perf_counter_ns(),process_time_ns()
        if self.joint is not None:
            return self._schedule_joint(timestamp, budget, started, cpu)
        opened=[]
        decisions=[]
        reason=None
        for entry in islice(self.queue.scan(),self.config.max_jobs_per_round):
            reason=budget.reason()
            if reason is not None:
                self.queue.defer(entry,retry=True)
                break
            job=entry.job
            spec = self.decision_sample
            sample = (spec and job.job_id in spec["jobs"] and self.sample_records < spec["records_per_episode"])
            context = {}
            if sample:
                self.sample_records += 1
                context = {"waiting_sample": tuple(islice(self.queue.iter_pending_ids(), spec["waiting_per_record"])),
                           "waiting_total": len(self.queue),
                           "running_release_sample": tuple(islice(self.predicted_running.items(), spec["running_per_record"])),
                           "running_total": len(self.predicted_running)}
            compare = None
            if self.completion is not None:
                def compare(finalists, job_budget, state):
                    limits = self.completion.limits
                    waiting = self.queue.forecast_waiting(job.job_id, limits.waiting)
                    releases = tuple(self.releases.prefix(limits.known_releases + 1))
                    return self.completion.compare(job, finalists[:limits.candidates], job_budget, state,
                                                   timestamp, waiting, releases, sample=sample,
                                                   sample_changed=self.changed_predictions < self.changed_prediction_limit)
            with self.ledger.read():
                result=self.search.search(job,budget,retry_offset=self._attempts[job.job_id],
                                          sample_limit=spec["options_per_job"] if sample else 0,compare=compare,
                                          retain_outcomes=self.retain_candidate_outcomes)
                self.changed_predictions += "changed_prediction" in result.audit.get("completion", {})
                lease=None
                if result.selected is not None:
                    try:
                        lease=self.ledger.reserve_and_commit(result.selected.allocation,result.selected.generation)
                    except LedgerError as error:
                        result_status=type(error).__name__
                    else:
                        result_status="STARTED"
                else:
                    result_status=result.status
            if lease is None:
                transient=not result.complete or result.selected is not None
                if transient:
                    self._attempts[job.job_id]+=1
                self.queue.defer(entry,retry=transient)
            else:
                self.queue.admitted(entry)
                self._attempts.pop(job.job_id,None)
                opened.append((entry,result.selected,lease))
                if self.releases is not None or self.predicted_running is not None:
                    end = timestamp + job.remaining_optimizer_steps * result.selected.iteration_seconds
                    if self.releases is not None:
                        self.releases.add(end, job.job_id, ReleasePrediction(job.job_id, end, lease.claims))
                    if self.predicted_running is not None:
                        self.predicted_running[job.job_id] = end
            decisions.append({"job":job.job_id,"status":result_status,"complete_search":result.complete,
                              "priority_aged":self.queue.effective_priority(entry,timestamp),
                              "chosen_plan":lease.plan_id if lease else None,
                              "chosen_placement":lease.placement_id if lease else None,
                              "nodes":tuple(n.node_id for n in result.selected.allocation.placement.nodes) if lease else (),
                              **context,**result.audit,**({"candidate_outcomes": result.evaluations} if self.retain_candidate_outcomes else {})})
        return opened,{"at":timestamp,"scheduler_wall_ns":perf_counter_ns()-started,"scheduler_cpu_ns":process_time_ns()-cpu,
                       "arrived_or_reactivated":len(decisions),"started":len(opened),"pending":len(self.queue),
                       "round_exhaustion":reason,"round_evaluated":budget.round_evaluated,"decisions":decisions}


    def _schedule_joint(self, at, manager, start_ns, cpu_ns):
        limit = min(self.joint.limits.waiting, self.config.max_jobs_per_round or self.joint.limits.waiting)
        entries = tuple(islice(self.queue.scan(), limit))
        tail = self.queue.ready()
        opened, decisions = [], []
        audit = {"status": "NO_READY_WINDOW", "reason": "", "waiting": len(entries)}
        if entries:
            head = entries[0]
            head_budget = manager.start_job()
            with self.ledger.read() as state:
                fallback = self.search.search(head.job, manager, job_budget=head_budget,
                                              retry_offset=self._attempts[head.job.job_id], retain_outcomes=False)
                offers = None
                if len(entries) > 1:
                    releases = tuple(self.releases.prefix(self.joint.limits.known_releases + 1))
                    offers, audit = self.joint.select(at, entries, state, releases, manager, head_budget)
                    if offers is not None and (reason := manager.reason()) is not None:
                        offers = None
                        audit.update(status="FALLBACK", reason=reason)
                else:
                    audit.update(status="NO_QUEUE_COMBINATION")
                if offers is None:
                    # This candidate already passed on the real snapshot using the original scoring.
                    work = entries[:1]
                    self.queue.park_window(entries[1:])
                else:
                    work = entries
                for entry in work:
                    owner = entry.job.job_id
                    if offers is None:
                        candidate = fallback.selected
                        status = fallback.status
                    elif option := offers.get(owner):
                        candidate = self.search.bound.bind(option.template, option.physical, entry.job, state)
                        status = "PLAN_BINDING_UNAVAILABLE"
                    else:
                        candidate = None
                        status = "WAITING_FOR_RELEASE"
                    lease = None
                    if candidate is not None:
                        try:
                            lease = self.ledger.reserve_and_commit(candidate.allocation, candidate.generation)
                        except LedgerError as error:
                            status = type(error).__name__
                        else:
                            status = "STARTED"
                    if lease is None:
                        transient = (candidate is not None or status == "PLAN_BINDING_UNAVAILABLE"
                                     or (offers is None and not fallback.complete))
                        if transient:
                            self._attempts[owner] += 1
                            self.queue.park_window((entry,))
                        else:
                            self.queue.defer(entry)
                    else:
                        self.queue.admitted(entry)
                        self._attempts.pop(owner, None)
                        opened.append((entry, candidate, lease))
                        end = at + entry.job.remaining_optimizer_steps * candidate.iteration_seconds
                        self.releases.add(end, owner, ReleasePrediction(owner, end, lease.claims))
                    decisions.append({"job": owner, "status": status, "chosen_plan": lease.plan_id if lease else None,
                                      "chosen_placement": lease.placement_id if lease else None,
                                      **({"limits": fallback.audit["limits"]} if offers is None else {})})
        return opened, {"at": at, "scheduler_wall_ns": perf_counter_ns() - start_ns,
                        "scheduler_cpu_ns": process_time_ns() - cpu_ns, "started": len(opened),
                        "pending": len(self.queue), "round_exhaustion": manager.reason(),
                        "round_evaluated": manager.round_evaluated, "decisions": decisions,
                        "rolling_progress": bool(entries and tail), "joint": audit}


def replay(scheduler,submissions,*,horizon_seconds,retry_seconds,max_idle_retries):
    """All submissions participate in cohort metrics, even when the search cannot drain."""
    if horizon_seconds<=0 or retry_seconds<=0 or max_idle_retries<0:
        raise ValueError("Invalid replay bounds")
    arrivals=tuple(submissions)
    owners={s.job.job_id for s in arrivals}
    if len(owners)!=len(arrivals):
        raise ValueError("Duplicate owner in replay")
    if owners & getattr(scheduler.demands,"owners",set()):
        raise ValueError("Real submissions and demand probes need disjoint owner IDs")
    events=[]
    serial=count()
    for submission in arrivals:
        heapq.heappush(events,(submission.timestamp,1,next(serial),submission))
    running={}
    records={}
    completed={}
    rounds=[]
    resource_kinds=(ResourceKind.GPU_SLOT,ResourceKind.CPU,ResourceKind.HOST_RAM)
    used=Counter()
    integrated=Counter()
    with scheduler.ledger.read() as state:
        capacity=Counter()
        for key,value in state.capacity_limits().items():
            if key.kind in resource_kinds and (key.kind==ResourceKind.GPU_SLOT or key.domain_id is None) and value is not None:
                capacity[key.kind]+=value
        for key,value in state.usage().items():
            if key.kind in resource_kinds and (key.kind==ResourceKind.GPU_SLOT or key.domain_id is None):
                used[key.kind]+=value

    def reserve(lease,direction):
        for claim in lease.claims:
            if claim.key.kind in resource_kinds and (claim.key.kind==ResourceKind.GPU_SLOT or claim.key.domain_id is None):
                used[claim.key.kind]+=direction*claim.amount
                if not 0<=used[claim.key.kind]<=capacity[claim.key.kind]:
                    raise RuntimeError("Reservation integral diverged from ledger capacities")

    now=0.
    retries=0
    while events and events[0][0]<=horizon_seconds:
        tick=events[0][0]
        for kind in resource_kinds:
            integrated[kind]+=(tick-now)*used[kind]
        now=tick
        batch=[]
        trigger=False
        while events and events[0][0]==tick:
            _,kind,_,payload=heapq.heappop(events)
            if kind==0:
                job_id=payload
                lease,_=scheduler.release(job_id)
                reserve(lease,-1)
                running.pop(job_id)
                completed[job_id]=tick
                trigger=True
            elif kind==1:
                batch.append((payload.job,payload.priority))
                trigger=True
            else:
                trigger=True
        if batch:
            scheduler.queue.submit_batch(tick,batch)
        if trigger:
            scheduler.queue.wake_retries()
        if not scheduler.queue.ready():
            continue
        starts,row=scheduler.schedule(tick)
        rounds.append(row)
        retries=0 if starts or batch else retries+1
        for request,selected,lease in starts:
            job=request.job
            duration=selected.iteration_seconds*job.remaining_optimizer_steps
            reserve(lease,1)
            running[job.job_id]=lease
            records[job.job_id]=(tick,lease.plan_id,lease.placement_id,
                tuple((p.node_id,tuple(r.gpu_id for r in p.ranks)) for p in selected.allocation.placement.nodes))
            heapq.heappush(events,(tick+duration,0,next(serial),job.job_id))
        if (scheduler.queue.ready() or scheduler.queue.retry_ready) and retries<max_idle_retries:
            planned=tick+retry_seconds
            if not events or events[0][0]>planned:
                heapq.heappush(events,(planned,2,next(serial),None))
    scheduler.ledger.validate()
    finished=len(completed)==len(arrivals)
    jobs=[]
    for submission in arrivals:
        job=submission.job.job_id
        placement=records.get(job)
        jobs.append({"job":job,"arrival":submission.timestamp,"start":placement[0] if placement else None,
                     "finished":completed.get(job),"plan":placement[1] if placement else None,
                     "placement":placement[2] if placement else None,"nodes_and_gpus":placement[3] if placement else (),
                     "jct":completed[job]-submission.timestamp if job in completed else None})
    summary={"submitted":len(arrivals),"started":len(records),"completed":len(completed),
             "admission_rate":len(records)/len(arrivals) if arrivals else None,
             "mean_jct":mean(j["jct"] for j in jobs) if finished and jobs else None,
             "makespan":max(completed.values())-min(s.timestamp for s in arrivals) if finished and jobs else None,
             "termination":"COMPLETE" if finished else "SAFETY_LIMIT" if events else
             "SEARCH_INCOMPLETE" if scheduler.queue.ready() or scheduler.queue.retry_ready else "BLOCKED",
             "reservation":{str(k):integrated[k]/(now*capacity[k]) if now and capacity[k] else None for k in resource_kinds},
             "cache":{"feasibility_hits":scheduler.search.cache.hits,"feasibility_misses":scheduler.search.cache.misses,
                      "candidate_hits":scheduler.search.bound.hits,"candidate_misses":scheduler.search.bound.misses,
                      "fragmentation_hits":scheduler.demands.cache.hits,"fragmentation_misses":scheduler.demands.cache.misses},
             "rounds":len(rounds)}
    return summary,rounds,jobs
