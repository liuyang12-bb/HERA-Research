"""Event replay and invariant checks shared by the three H2.7 ranking policies."""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import random
from statistics import mean

from hera.ledger import NodeResourceLedger
from hera.models import Job
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKind
from hera.scheduler import JobSubmit, TraceReplay
from hera.scheduler.events import SimulatedExecution
from hera.scheduler.opportunity import QueueScheduler

from .model import Catalog, SIMULATION, snapshot
from .policies import PlacementPolicy, VisiblePlan


POLICIES = ("FastestFeasible", "KneeBestFit", "HERA")


@dataclass(frozen=True)
class Request:
    job: str
    model: str
    at: int
    steps: int


@dataclass(frozen=True)
class Case:
    mode: str
    condition: str
    load: str
    seed: int
    nodes: int = 2
    cards: int = 2
    template_factor: int = 1
    scale: int = 1

    @property
    def label(self):
        return f"{self.mode}-{self.nodes}x{self.cards}-{self.condition}-{self.load}-s{self.seed}-time{self.scale}"


def requests(cfg, models, seed, load, scale, *, count=None):
    recipe = cfg["workloads"]
    jobs = random.Random(seed)
    arrivals = random.Random(seed ^ 0x27A0)
    clock = 0
    for index in range(recipe["count"] if count is None else count):
        if index:
            clock += arrivals.choice(recipe["gaps_seconds"][load])
        model = jobs.choices(models,weights=recipe["model_weights"],k=1)[0]
        steps = jobs.choice(recipe["steps"])
        yield Request(f"j{index:03d}",model,clock*scale,steps)


class Inputs:
    def __init__(self, cfg, curves, case, *, count=None, inventory_override=None):
        inventory,budgets = snapshot(cfg,curves,case.condition,nodes=case.nodes,cards=case.cards,factor=case.template_factor)
        self.inventory = inventory if inventory_override is None else inventory_override
        self.budgets = budgets
        self.catalog = Catalog(cfg,curves,self.inventory,case.scale)
        self.case = case
        workloads = {curve.model:curve.plan.workload for curve in curves}
        if any(workloads[c.model] != c.plan.workload and workloads[c.model].key != c.plan.workload.key for c in curves):
            raise ValueError("One workload model has diverging measured identities")
        self.requests = tuple(requests(cfg,sorted(workloads),case.seed,case.load,case.scale,count=count))
        self.jobs = {r.job:Job(r.job,workloads[r.model],r.steps,workloads[r.model].source) for r in self.requests}
        self.models = {r.job:r.model for r in self.requests}
        self.pools = {owner:self.catalog.generate(job) for owner,job in self.jobs.items()}
        serial = sum(r.steps*max(max(c.seconds,c.execution_seconds) for c in curves if c.model == r.model)
                     *case.scale for r in self.requests)
        self.horizon = self.requests[-1].at + serial*cfg["timing"]["horizon_serial_multiplier"]
        self.pool_ids = {owner:tuple(option.candidate_id for option in pool.options)
                         for owner,pool in self.pools.items()}
        keys = json.dumps(self.pool_ids,sort_keys=True,separators=(",",":")).encode()
        self.pool_sha256 = sha256(keys).hexdigest()

    def submit(self):
        return (JobSubmit(r.at,self.jobs[r.job]) for r in self.requests)

    def manifest(self):
        return {"trace_id":self.case.label, "data_class":SIMULATION, **asdict(self.case),
                "horizon_seconds":self.horizon,"budgets":self.budgets,
                "candidate_pool_sha256":self.pool_sha256,"jobs":[asdict(req) for req in self.requests],
                "candidate_ids_by_job":self.pool_ids,"position_count":len(self.catalog.positions),
                "search_budget_per_plan":self.catalog.generator.search_budget,
                "top_k":self.catalog.generator.top_k}


def _fit_status(option, snapshot):
    return JointPlacementOptimizer.evaluate(option.allocation,snapshot).status


def structural_check(cfg, curves, case):
    inp = Inputs(cfg,curves,case,count=1)
    catalog = inp.catalog
    first = list(catalog.curves.values())
    models = {curve.model:curve.plan.workload for curve in first}
    expected_gpus = {gpu.gpu_id for node in inp.inventory.nodes for gpu in node.gpus}
    expected_nodes = {node.node_id for node in inp.inventory.nodes}
    options = {}
    signatures = {}
    for name,workload in sorted(models.items()):
        profiles = catalog.generate(Job(f"proof-{name}",workload,1,workload.source)).options
        options[name] = profiles
        status = Counter()
        feasible_nodes = set()
        placements = {}
        for option in profiles:
            rank = option.allocation.placement.nodes[0]
            placements.setdefault(option.allocation.plan.plan_id,set()).add(rank.ranks[0].gpu_id)
            check = _fit_status(option,inp.inventory)
            status[check] += 1
            if check == "PASS":
                feasible_nodes.add(rank.node_id)
        if not placements or any(seen != expected_gpus for seen in placements.values()) or feasible_nodes != expected_nodes:
            raise ValueError(f"Empty-cluster coverage/feasibility check failed for {case.label}/{name}")
        signatures[name] = {"options":len(profiles),"status":dict(status),"feasible_nodes":sorted(feasible_nodes)}
    witnesses = {}
    for model,choices in options.items():
        peer = Job(f"other-{model}",models[model],1,models[model].source)
        peers = catalog.generate(peer).options
        for option in choices:
            if _fit_status(option,inp.inventory) != "PASS":
                continue
            ledger = NodeResourceLedger(inp.inventory)
            ledger.commit(ledger.reserve(option.allocation,0).lease_id)
            occupied = option.allocation.placement.nodes[0]
            for second in peers:
                placed = second.allocation.placement.nodes[0]
                if placed.node_id != occupied.node_id or placed.ranks[0].gpu_id == occupied.ranks[0].gpu_id:
                    continue
                if _fit_status(second,inp.inventory) != "PASS":
                    continue
                report = JointPlacementOptimizer.evaluate(second.allocation,ledger.snapshot())
                prefix = {check.subject.split("/",1)[0] for check in report.checks if check.code=="CAPACITY_EXCEEDED"}
                for kind in sorted(prefix & {"CPU","HOST_RAM"}):
                    witnesses.setdefault(kind, {"node":placed.node_id,"first_gpu":occupied.ranks[0].gpu_id,
                        "second_gpu":placed.ranks[0].gpu_id,"first_plan":option.allocation.plan.strategy,
                        "second_plan":second.allocation.plan.strategy})
            if {"CPU","HOST_RAM"} <= witnesses.keys():
                break
    return {"condition":case.condition,"nodes":case.nodes,"cards_per_node":case.cards,
            "models":signatures,"host_contention_witnesses":witnesses}


def execution_oracle(catalog):
    def execute(option):
        source = catalog.curves[option.allocation.plan.plan_id]
        failures = []
        if source.execution_rss > source.ram:
            failures.append(f"RAM_DEMAND_UNDERESTIMATED({source.execution_rss}>{source.ram})")
        if source.execution_vram > source.vram:
            failures.append(f"VRAM_DEMAND_UNDERESTIMATED({source.execution_vram}>{source.vram})")
        if failures:
            return SimulatedExecution(0,"; ".join(failures))
        return SimulatedExecution(source.execution_seconds*catalog.scale*option.allocation.job.remaining_optimizer_steps)
    return execute


def check_timeline(result, inventory):
    """Independently verify every admission/release against all ledger domain capacities."""
    limits = inventory.capacity_limits()
    usage = Counter()
    active = {}
    rounds = iter(result.rounds)
    peak = Counter()
    for _,event,owner in result.events:
        if event=="SchedulingRound":
            current = next(rounds)
            for decision in current.decisions:
                if decision.lease is None:
                    continue
                if decision.job_id in active:
                    raise ValueError("A running job tried to start again")
                active[decision.job_id] = decision.lease.claims
                for claim in decision.lease.claims:
                    usage[claim.key] += claim.amount
                    limit = limits[claim.key]
                    if limit is None or usage[claim.key] > limit:
                        raise ValueError(f"Cross-job resource violation at {claim.key}")
                    peak[claim.key] = max(peak[claim.key],usage[claim.key])
        elif event=="ResourceRelease":
            for claim in active.pop(owner):
                usage[claim.key] -= claim.amount
                if usage[claim.key]<0:
                    raise ValueError("Release produced a negative reservation")
    if set(active) != set(result.running):
        raise ValueError("Release audit diverged from the simulator")
    if any(value for value in usage.values()) and not active:
        raise ValueError("A fully released trace retained reservations")
    return {str(key):value for key,value in peak.items()}


def blocked_time(result, inp):
    """Integral of post-round idle slots on which a pending job lacks modeled host capacity."""
    by_model = {
        model: tuple(c for c in inp.catalog.curves.values() if c.model==model)
        for model in set(inp.models.values())
    }
    seconds = gpu_seconds = 0.
    windows = []
    for index,rnd in enumerate(result.rounds):
        end = result.rounds[index+1].at if index+1<len(result.rounds) else result.observation_end_seconds
        blocked = {inp.models[d.job_id] for d in rnd.decisions if d.lease is None}
        if not blocked or end<=rnd.at:
            continue
        contributors = {}
        for node,remaining in rnd.residual["nodes"].items():
            slots = sum(remaining["free_gpu_slots_by_sku"].values())
            if not slots:
                continue
            cpu = remaining["free_host_capacity"][f"CPU/{node}"]
            ram = remaining["free_host_capacity"][f"HOST_RAM/{node}"]
            if any(all(c.cpu>cpu or c.ram>ram for c in by_model[name]) for name in blocked):
                contributors[node] = slots
        if contributors:
            seconds += end-rnd.at
            gpu_seconds += (end-rnd.at)*sum(contributors.values())
            windows.append({"from":rnd.at,"to":end,"gpu_slots":contributors,"waiting_models":sorted(blocked)})
    return seconds,gpu_seconds,windows


def _decision_record(decision, policy):
    selected = decision.selected
    failures = Counter(check.code for entry in decision.evaluations for check in entry.feasibility.checks
                       if check.status != "PASS")
    eligible = tuple(e.option.candidate_id for e in decision.evaluations if e.eligible)
    explained = policy.decision_context.get((decision.job_id,decision.generation))
    return {"job":decision.job_id,"result":decision.outcome,"generation":decision.generation,
            "selected":None if selected is None else selected.candidate_id,
            "considered":len(decision.evaluations),"eligible":eligible,
            "rejection_reasons":dict(failures),"score":asdict(decision.score) if decision.score else None,
            "context":explained}


def execute(inp, cfg, name, *, details=True):
    visible = tuple(VisiblePlan(c.model,c.configuration,c.plan,c.seconds,c.cpu,c.ram)
                    for c in inp.catalog.curves.values())
    policy = PlacementPolicy(name,visible,cfg)
    ledger = NodeResourceLedger(inp.inventory)
    replay = TraceReplay(QueueScheduler(ledger,policy),lambda job:inp.pools[job.job_id],
                         execution_model=execution_oracle(inp.catalog))
    result = replay.run(inp.submit(),horizon_seconds=inp.horizon,simulate_execution=True,drain=True)
    if {owner:tuple(option.candidate_id for option in pool.options)
            for owner,pool in result.candidate_sets.items()} != inp.pool_ids:
        raise ValueError("Policy run did not submit every job with the shared exact candidate pool")
    peak = check_timeline(result,inp.inventory)
    ids = {"trace_id":inp.case.label,"data_class":SIMULATION,**asdict(inp.case),"policy":name}
    start_times = {d.job_id:r.at for r in result.rounds for d in r.decisions if d.lease is not None}
    jobs = []
    for req in inp.requests:
        chosen = result.starts.get(req.job)
        start, finish = start_times.get(req.job), result.completions.get(req.job)
        failure = result.failures.get(req.job)
        placement = {}
        curve = None
        selected = None
        if chosen is not None:
            selected = chosen.selected
            key = selected.allocation.plan.plan_id,selected.allocation.placement.placement_id
            curve = inp.catalog.curves[key[0]]
            placement = inp.catalog.positions[key]
        status = "COMPLETED" if finish is not None else "EXECUTION_FAILURE" if failure else "RUNNING" if chosen else "BLOCKED"
        jobs.append({**ids, "job":req.job,"model":req.model,"steps":req.steps,"arrival_seconds":req.at,
                     "status":status,"start_seconds":start,"completion_seconds":finish,
                     "wait_seconds":None if start is None else start-req.at,"jct_seconds":None if finish is None else finish-req.at,
                     "selected_candidate_id":selected.candidate_id if selected else None,
                     "configuration":curve.configuration if curve else None,"modeled_plan_id":curve.plan.plan_id if curve else None,
                     "node":placement.get("node_id"),"gpu":placement.get("gpu_id"),"modeled_placement_id":placement.get("modeled_placement_id"),
                     "predicted_step_seconds":None if curve is None else curve.seconds*inp.case.scale,
                     "execution_step_seconds":None if finish is None else curve.execution_seconds*inp.case.scale,
                     "cpu_millicores":curve.cpu if curve else None,"ram_bytes":curve.ram if curve else None,
                     "failure_reason":failure})
    complete = len(result.completions)==len(jobs)
    blocked, gpu_blocked, windows = blocked_time(result,inp)
    metrics = {**ids,"candidate_pool_sha256":inp.pool_sha256,"termination":result.termination,"submitted":len(jobs),
               "started":len(result.starts),"completed":len(result.completions),"failures":len(result.failures),
               "completion_rate":len(result.completions)/len(jobs),
               "mean_jct_seconds":mean(j["jct_seconds"] for j in jobs) if complete else None,
               "mean_wait_seconds":mean(j["wait_seconds"] for j in jobs) if complete else None,
               "makespan_seconds":max(result.completions.values())-inp.requests[0].at if complete else None,
               "host_blocked_idle_seconds":blocked,"host_blocked_idle_gpu_seconds":gpu_blocked,
               "gpu_reservation":result.utilization["GPU_SLOT"],"cpu_reservation":result.utilization["CPU"],
               "ram_reservation":result.utilization["HOST_RAM"],
               "scheduler_wall_ns":sum(r.elapsed_ns for r in result.rounds),"rounds":len(result.rounds),
               "observation_seconds":result.observation_end_seconds,"horizon_seconds":inp.horizon}
    log = {"metrics":metrics,"peak_ledger_reservations":peak,"blocked_windows":windows,"events":result.events}
    if details:
        log["decisions"] = [{"at":r.at,"residual_after":r.residual,"decisions":[_decision_record(d,policy) for d in r.decisions]}
                            for r in result.rounds]
    return metrics,jobs,log
