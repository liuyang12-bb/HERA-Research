"""Common best-fit and the H2.7 relative-time Pressure-Gated policy."""

from collections import Counter
from dataclasses import dataclass

from hera.resources import ResourceKind
from hera.scheduler.policies import RankedChoice, Score


@dataclass(frozen=True)
class Host:
    cpu: int
    ram: int
    free_cpu: int
    free_ram: int
    free_gpu: int


@dataclass(frozen=True)
class VisiblePlan:
    model: str
    configuration: str
    plan: object
    seconds: float
    cpu: int
    ram: int


def host_state(snapshot):
    capacities = snapshot.capacity_limits()
    usage = snapshot.usage()
    values = {(key.node_id,key.kind):(amount,amount-usage.get(key,0)) for key,amount in capacities.items()
              if key.domain_id is None and key.kind in (ResourceKind.CPU,ResourceKind.HOST_RAM)}
    return {
        node.node_id: Host(cpu,ram,available_cpu,available_ram,
                      sum(snapshot.gpu_owner(gpu.gpu_id) is None for gpu in node.gpus))
        for node in snapshot.nodes
        for cpu,available_cpu in (values[node.node_id,ResourceKind.CPU],)
        for ram,available_ram in (values[node.node_id,ResourceKind.HOST_RAM],)
    }


def _node(item):
    return item.option.allocation.placement.nodes[0].node_id


def _curve(item, curves):
    return curves[item.option.allocation.plan.plan_id]


def best_fit(item, hosts, curves):
    host = hosts[_node(item)]
    need = _curve(item, curves)
    residual = (host.free_cpu-need.cpu)/host.cpu + (host.free_ram-need.ram)/host.ram
    return residual,*item.option.placement_key,item.option.candidate_id


def knees(curves, relative):
    result = {}
    for model in sorted({curve.model for curve in curves}):
        profiles = tuple(curve for curve in curves if curve.model == model)
        threshold = min(curve.seconds for curve in profiles)*relative
        target = min((curve for curve in profiles if curve.seconds <= threshold),
                     key=lambda c:(c.cpu,c.seconds,c.ram,c.configuration))
        result[model] = target,threshold
    return result


class PlacementPolicy:
    def __init__(self, mode, visible_plans, cfg):
        if mode not in ("FastestFeasible","KneeBestFit","HERA"):
            raise ValueError(f"Unsupported placement policy: {mode}")
        self.name = mode
        self.curves = {choice.plan.plan_id:choice for choice in visible_plans}
        self.knees = knees(tuple(self.curves.values()),cfg["knee_relative"])
        self.models_by_workload = {curve.plan.workload.key:curve.model for curve in self.curves.values()}
        self.settings = cfg["hera"]
        self.round_jobs = ()
        self.decision_context = {}

    def set_round(self, jobs, candidates):
        # Only arrived jobs are given by QueueScheduler. The execution oracle is separate.
        self.round_jobs = tuple(jobs)

    def rank(self, snapshot, job, evaluations):
        eligible = [item for item in evaluations if item.eligible]
        if not eligible:
            return ()
        hosts = host_state(snapshot)
        fit = lambda item:best_fit(item,hosts,self.curves)
        if self.name == "FastestFeasible":
            return tuple(RankedChoice(item) for item in sorted(eligible,key=lambda x:(x.option.iteration_seconds,fit(x))))
        model = self.models_by_workload[job.workload.key]
        if self.name == "KneeBestFit":
            target, threshold = self.knees[model]

            def order(item):
                curve = _curve(item,self.curves)
                within = curve.seconds <= threshold
                return (curve.plan.plan_id != target.plan.plan_id, not within,
                        curve.cpu if within else 0, curve.seconds, fit(item))

            return tuple(RankedChoice(item) for item in sorted(eligible,key=order))
        return self._rank_hera(snapshot,job,eligible,hosts,fit)

    def _rank_hera(self, snapshot, job, eligible, hosts, fit):
        visible = {peer.job_id:peer for peer in self.round_jobs if peer.job_id != job.job_id
                   and not any(lease.owner_id == peer.job_id and lease.state.active for lease in snapshot.allocations)}
        weights = Counter(self.models_by_workload[peer.workload.key] for peer in visible.values())
        for model in self.knees:
            weights[model] += 1
        forecasts = tuple((self.knees[model][0],weight) for model,weight in sorted(weights.items()))
        masses = {(curve.cpu,curve.ram) for curve in self.curves.values() if weights[curve.model]}
        fastest = min(item.option.iteration_seconds for item in eligible)
        settings = self.settings
        gmin = settings["min_free_gpus_for_gate"]
        coeff = settings["weights"]
        gated = {}
        for node,host in hosts.items():
            feasible = [(cpu,ram) for cpu,ram in masses if cpu <= host.free_cpu and ram <= host.free_ram]
            gated[node] = (
                host.free_gpu >= gmin and host.free_gpu*max((cpu for cpu,_ in feasible),default=0) > host.free_cpu,
                host.free_gpu >= gmin and host.free_gpu*max((ram for _,ram in feasible),default=0) > host.free_ram,
            )
        choices = []
        details = {"visible_waiting_jobs":list(visible), "forecast_weights":dict(weights),
                   "fastest_feasible_step_seconds":fastest,"excluded_by_relative_guard":0}
        for item in eligible:
            performance = item.option.iteration_seconds
            if performance > fastest*settings["max_relative_service"]:
                details["excluded_by_relative_guard"] += 1
                continue
            node = _node(item)
            host = hosts[node]
            curve = _curve(item,self.curves)
            cpu_gate,ram_gate = gated[node]
            lost = stranded_after(host,curve,forecasts)
            score = Score(fastest/performance,coeff["cpu"]*cpu_gate*curve.cpu/host.cpu,
                          coeff["ram"]*ram_gate*curve.ram/host.ram,0.,coeff["fragmentation"]*lost,0.)
            choices.append(RankedChoice(item,score))
        ranked = tuple(sorted(choices,key=lambda c:(-c.score.total,c.evaluation.option.iteration_seconds,fit(c.evaluation))))
        winner = ranked[0]
        node = _node(winner.evaluation)
        details.update({"chosen_gate_cpu_ram":gated[node],"chosen_node_before":hosts[node].__dict__})
        self.decision_context[job.job_id,snapshot.generation] = details
        return ranked


def stranded_after(host, curve, forecasts):
    """Extra forecast slots lost beyond the single GPU consumed by this allocation."""
    loss = 0
    for probe,weight in forecasts:
        before = min(host.free_gpu,host.free_cpu//probe.cpu,host.free_ram//probe.ram)
        with_job = min(host.free_gpu-1,(host.free_cpu-curve.cpu)//probe.cpu,(host.free_ram-curve.ram)//probe.ram)
        loss += weight*max(0,before-with_job-1)
    return loss/(host.free_gpu*sum(weight for _,weight in forecasts))
