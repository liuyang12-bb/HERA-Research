"""Opt-in CPU scalability scenarios and an unchanged H2.7 comparison entry."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import gzip
import json
from math import ceil, comb
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc

from experiments.hera.h2_7.model import DESIGN as OLD_CONFIG
from experiments.hera.h2_7.policies import PlacementPolicy, VisiblePlan
from hera.candidates import CandidateGenerator, GeneratedCandidate, PlanOption
from hera.ledger import NodeResourceLedger
from hera.ledger.indexed import ResourceStateSummary
from hera.models import Unit
from hera.placement import PlacementIntent
from hera.resources import ResourceSnapshot
from hera.scheduler import FragmentationEstimator, JobSubmit, TraceReplay
from hera.scheduler.incremental_fragmentation import FragmentationCache
from hera.scheduler.opportunity import QueueScheduler
from hera.scheduler.scalable import ScalableScheduler, replay
from hera.search.budget import SearchConfig

from .fixture import ROOT, fixture, probes, stored_design


VARIANTS=("A_h27_original","B_cache","C_incremental","D_index","E_scalable")


class LegacyMarginal:
    """The original exact estimator, used only by the isolated B comparator."""

    def __init__(self,state,pool,capacity):
        self.state=state
        self.estimator=FragmentationEstimator(pool)
        self.cache=FragmentationCache(0)
        self.prior=None
        self.prior_generation=-1

    def marginal_loss(self,instance,claims,max_alternatives):
        self.cache.get(None)
        state=self.state
        snapshot=ResourceSnapshot(state.generation,state.topology_revision,state.nodes,state.links,
                                  tuple(l for entries in state._owners.values() for l in entries))
        if self.prior_generation!=state.generation:
            self.prior=self.estimator.observe(snapshot)
            self.prior_generation=state.generation
        candidate=GeneratedCandidate(instance.allocation,instance.prediction(),(instance.template.plan.source,))
        return self.estimator.marginal_loss(candidate,snapshot,self.prior),0


def legacy_h27(inventory,catalog,submissions,settings,horizon):
    """Run H2.7 QueueScheduler/PlacementPolicy/TraceReplay with the synthetic inputs.

    This entry supports the benchmark's single-node profile shapes. The gang fixture
    is exercised separately because H2.7's reservation-price heuristic was single-node.
    """
    templates={p.plan.plan_id:p for plans in catalog.full.values() for p in plans}
    state=ResourceStateSummary(inventory)
    profiles={key:VisiblePlan(p.plan.workload.model_revision,p.plan.strategy,p.plan,p.seconds,
                             sum(r.cpu.demand(Unit.MILLICORES)*g.count for r,g in zip(p.ranks,p.plan.gpu.groups)),
                             sum(r.ram.demand(Unit.RAM_BYTES)*g.count for r,g in zip(p.ranks,p.plan.gpu.groups)))
              for key,p in templates.items()}
    plans=[PlanOption(p.plan,PlacementIntent(local_numa_required=True)) for p in templates.values()]

    class Projection(CandidateGenerator):
        @staticmethod
        def _bind(job,plan,placement,records):
            instance=templates[plan.plan_id].bind(job,placement,state)
            return GeneratedCandidate(instance.allocation,instance.prediction(),(plan.source,))

    class Evidence:
        @staticmethod
        def resolve(*args):
            return ()

    class MeasuredQueue(QueueScheduler):
        def __init__(self,ledger,policy):
            super().__init__(ledger,policy)
            self.cpu_times=[]

        def schedule(self,snapshot,jobs,candidates):
            at=process_time_ns()
            results=super().schedule(snapshot,jobs,candidates)
            self.cpu_times.append(process_time_ns()-at)
            return results

    placements_per_plan=max(sum(comb(sum(gpu.sku==group.sku for gpu in node.gpus),group.count)
                                for node in inventory.nodes)
                            for plan in plans for group in plan.plan.gpu.groups)
    if settings.max_placements_per_plan is not None:
        placements_per_plan=min(placements_per_plan,settings.max_placements_per_plan)
    placements_per_plan=max(1,placements_per_plan)
    cap=settings.max_candidates_per_job or len(plans)*placements_per_plan
    provider=Projection(top_k=cap,placements_per_plan=placements_per_plan,
                        search_budget=settings.max_branches_per_plan or placements_per_plan)
    old_cfg=json.loads(OLD_CONFIG.read_text(encoding="utf-8"))
    ranking=PlacementPolicy("HERA",tuple(profiles.values()),old_cfg)
    ledger=NodeResourceLedger(inventory)
    queue=MeasuredQueue(ledger,ranking)
    runner=TraceReplay(queue,lambda j:provider.generate(j,plans,inventory,Evidence()))
    result=runner.run((JobSubmit(s.timestamp,s.job) for s in submissions),
                      horizon_seconds=horizon,simulate_execution=True,drain=True)
    starts={d.job_id:r.at for r in result.rounds for d in r.decisions if d.lease is not None}
    jobs=[{"job":item.job.job_id,"arrival":item.timestamp,"start":starts.get(item.job.job_id),
           "finished":result.completions.get(item.job.job_id),
           "jct":result.completions[item.job.job_id]-item.timestamp if item.job.job_id in result.completions else None,
           "plan":result.starts[item.job.job_id].lease.plan_id if item.job.job_id in result.starts else None}
          for item in submissions]
    rounds=[{"at":round_.at,"scheduler_wall_ns":round_.elapsed_ns,"scheduler_cpu_ns":cpu,
             "round_evaluated":sum(len(d.evaluations) for d in round_.decisions),
             "decisions":[{"job":d.job_id,"status":d.outcome,"complete_search":not result.candidate_sets[d.job_id].search_limited,
                           "chosen_plan":d.lease.plan_id if d.lease else None,
                           "feasible":sum(e.eligible for e in d.evaluations),"feasibility_calls":len(d.evaluations)}
                          for d in round_.decisions]}
            for round_,cpu in zip(result.rounds,queue.cpu_times,strict=True)]
    completed=len(result.completions)
    return {"submitted":len(jobs),"started":len(starts),"completed":completed,
            "admission_rate":len(starts)/len(jobs),"mean_jct":result.mean_jct_seconds if completed==len(jobs) else None,
            "makespan":max(result.completions.values())-min(result.submissions.values()) if completed==len(jobs) else None,
            "termination":result.termination,"reservation":result.utilization,"rounds":len(rounds),
            "candidate_generation_ns":sum(result.generation_ns.values()),
            "placement_branches":sum(p.explored_branches for p in result.candidate_sets.values())},rounds,jobs


def settings_for(variant,settings):
    if variant=="E_scalable":
        return settings
    return replace(settings,pareto=False,indexed_nodes=variant=="D_index",exact_gpu_sets=True,
                   use_feasibility_cache=variant!="A_h27_original")


def percentiles(values):
    seq=sorted(values)
    if not seq:
        return None
    return {name:seq[max(0,ceil(q*len(seq))-1)] for name,q in (("p50",.50),("p95",.95),("p99",.99),("max",1.))}


def run_case(scale,budget,seed,variant,config,*,exact=False,overrides=None):
    design=stored_design()
    shape=design["scales"][scale]
    state,catalog,submissions=fixture(shape["nodes"],shape["gpus_per_node"],shape["jobs"],budget,seed)
    settings=settings_for(variant,config)
    if exact:
        settings=replace(settings,pareto=False,exact_gpu_sets=True,max_nodes_per_candidate=None,max_placements_per_plan=None,
                         max_plans_per_workload=None,max_candidates_per_job=None,max_branches_per_plan=None,
                         max_candidate_evaluations_per_round=None,max_jobs_per_round=None,
                         max_demands_per_evaluation=None,max_fragmentation_alternatives_per_round=None,
                         per_job_search_budget_ms=None,scheduling_round_budget_ms=None)
    if overrides:
        settings=replace(settings,**overrides)
    longest={key:max(p.seconds for p in plans) for key,plans in catalog.full.items()}
    horizon=max(sub.timestamp for sub in submissions)+1.01*sum(
        sub.job.remaining_optimizer_steps*longest[sub.job.workload.key] for sub in submissions
    )
    tracemalloc.start()
    begin,cpu=perf_counter_ns(),process_time_ns()
    try:
        if variant=="A_h27_original":
            metrics,rounds,jobs=legacy_h27(state,catalog,submissions,settings,horizon)
        else:
            distinct={s.job.workload.key:s.job.workload for s in submissions}
            pool=probes(state,catalog,settings,limit_per_plan=design["limit_probes_per_plan"],job_types=distinct.values())
            kwargs={"demand_factory":LegacyMarginal} if variant=="B_cache" else {}
            scheduler=ScalableScheduler(state,catalog,pool,settings,**kwargs)
            metrics,rounds,jobs=replay(scheduler,submissions,horizon_seconds=horizon,retry_seconds=design["retry_seconds"],
                                       max_idle_retries=design["max_idle_retries"])
        end=perf_counter_ns()
        peak=tracemalloc.get_traced_memory()[1]
        process=process_time_ns()-cpu
    finally:
        tracemalloc.stop()
    decisions=[d for r in rounds for d in r["decisions"]]
    unknown_fields=("node_candidates","node_search_ns","fragmentation_ns","fragmentation_calls")
    counts=Counter()
    for d in decisions:
        counts.update({k:d[k] for k in ("node_candidates","node_search_ns","fragmentation_ns","fragmentation_calls",
                                        "placement_branches","feasibility_calls","feasible","ranking_ns","enumeration_ns",
                                        "profile_lookup_ns","feasibility_ns") if k in d})
    stats={"scheduler_wall":percentiles([r["scheduler_wall_ns"] for r in rounds]),
           "scheduler_cpu":percentiles([r["scheduler_cpu_ns"] for r in rounds]),
           "scheduler_wall_ns":sum(r["scheduler_wall_ns"] for r in rounds),
           "scheduler_cpu_ns":sum(r["scheduler_cpu_ns"] for r in rounds),
           "peak_python_bytes_tracemalloc":peak,"end_to_end_wall_ns":end-begin,"end_to_end_cpu_ns":process,
           "p99_jct":percentiles([j["jct"] for j in jobs])["p99"] if metrics["mean_jct"] is not None else None,
           "incomplete_search_count":sum(not d["complete_search"] for d in decisions),
           "round_budget_triggers":sum(bool(r.get("round_exhaustion")) for r in rounds),
           "budget_labels":dict(Counter(label for d in decisions for label in d.get("limits",()))),
           "work_counts":{k:counts[k] if k in counts else None for k in (*unknown_fields,"placement_branches",
                          "feasibility_calls","feasible","ranking_ns","enumeration_ns","profile_lookup_ns","feasibility_ns")}}
    return {"data_class":"SYNTHETIC_FIXTURE","scale":scale,"condition":budget,"seed":seed,"variant":variant,
            "exact":exact,"configuration":asdict(settings),"cluster":shape,"metrics":{**metrics,**stats},
            "catalog_counts":catalog.counts,"rounds":rounds,"jobs":jobs}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale",choices=("small","A","B","C"),required=True)
    parser.add_argument("--condition",choices=("roomy","cpu_tight","ram_tight","mixed"),required=True)
    parser.add_argument("--variant",choices=VARIANTS,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--config",type=Path,default=ROOT/"search_config.json")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--execute-large",action="store_true",help="Explicit opt-in to a size A/B/C workload")
    parser.add_argument("--exact",action="store_true",help="Unbounded small-case quality reference")
    parser.add_argument("--hard-timeout",type=float,help="Run in a child and keep a TIMED_OUT record on failure")
    parser.add_argument("--overrides",type=Path,help="JSON search parameter changes on top of the selected variant")
    args=parser.parse_args(argv)
    if args.scale!="small" and not args.execute_large:
        parser.error("A, B and C require explicit --execute-large")
    if args.exact and args.scale!="small":
        parser.error("Exact unbounded comparison is restricted to the small fixture")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        parser.error("Refusing to overwrite an existing case archive")
    if args.hard_timeout is not None:
        all_args=list(sys.argv[1:] if argv is None else argv)
        ix=all_args.index("--hard-timeout")
        del all_args[ix:ix+2]
        try:
            subprocess.run([sys.executable,"-B","-X","utf8","-m",__spec__.name,*all_args],check=True,timeout=args.hard_timeout)
        except subprocess.TimeoutExpired:
            with gzip.open(args.out,"xt",encoding="utf-8",newline="\n") as archive:
                json.dump({"data_class":"SYNTHETIC_FIXTURE","scale":args.scale,"variant":args.variant,"seed":args.seed,
                           "condition":args.condition,"termination":"WALL_CLOCK_TIMEOUT","metrics":None,
                           "wall_clock_limit_seconds":args.hard_timeout},archive)
        return
    settings=SearchConfig.read(args.config)
    overrides=json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides else None
    row=run_case(args.scale,args.condition,args.seed,args.variant,settings,exact=args.exact,overrides=overrides)
    with gzip.open(args.out,"xt",encoding="utf-8",newline="\n") as archive:
        json.dump(row,archive,allow_nan=False,separators=(",",":"))
        archive.write("\n")
    print(row["variant"],row["metrics"]["termination"],row["metrics"]["completed"])


if __name__=="__main__":
    main()
