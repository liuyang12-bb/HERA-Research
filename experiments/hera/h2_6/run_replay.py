"""Replay measured H2.6 timing via H2.5 RealProfileAdapter, with explicit evidence boundaries."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import mean

from experiments.hera.h2_3.fixtures import Request,TraceInput,policies
from experiments.hera.h2_3.run_evaluation import json_line,write_csv,write_json
from experiments.hera.h2_4.run_replay import POLICIES,paired,run_policy
from experiments.hera.h2_5.real_adapter import RealProfileAdapter,_bind_profile,fixture_demands,FIXTURE_SOURCE
from hera.candidates import CandidateGenerator,EvidenceCatalog,PlacementEvidence,PlanOption
from hera.models import CPURequirement,EvidenceSource,EvidenceStatus,HostMemoryRequirement,Job,RequirementBinding,ResourceEvidence,ResourceRequirements,ResourceScope,ScopeKind,Unit,VRAMRequirement
from hera.placement import JointPlacementOptimizer
from hera.resources import GPUDevice,NodeResources,ResourceSnapshot
from hera.scheduler import ForecastDemand,FragmentationEstimator

from .collect import DESIGN
from .pressure import MIB


MODES=("certified_only","uncertified_empirical","fixture_configured","fixture_empirical")
ORIGIN=EvidenceSource("H2_6_OFFLINE_ONLY","v1","experiments/hera/h2_6/design.json")
OLD_FIXTURE=EvidenceSource(FIXTURE_SOURCE,"h2.6-v1",ORIGIN.locator, (("scope","configured proxy, not a physical certificate"),))
ESTIMATE_KEYS=(("cpu_peak_cores_sampled",Unit.MILLICORES),("tree_rss_peak_bytes",Unit.RAM_BYTES),
               ("vram_reserved_bytes",Unit.VRAM_BYTES))


def empirical(unit,value,mode,origin=ORIGIN):
    if type(value) is not int or value<=0:
        return ResourceEvidence.unknown(unit,origin,"No exact repeat estimate")
    if mode=="fixture_empirical":
        return ResourceEvidence(unit,EvidenceStatus.EXACT,origin,value=value,certified_lower=value,certified_upper=value)
    return ResourceEvidence(unit,EvidenceStatus.ESTIMATED,origin,value=value)


def _record(group,mode,estimate):
    observations=_bind_profile(group,None)
    if mode=="certified_only":
        return observations
    measured=group.binding
    scope=ResourceScope(ScopeKind.RANK,0)
    origin=EvidenceSource(ORIGIN.system,ORIGIN.revision,ORIGIN.locator,(("scope",mode),))
    if mode=="fixture_configured":
        cpu,ram,vram=fixture_demands(group.profile,OLD_FIXTURE)
    else:
        cpu,ram,vram=(empirical(unit,estimate["demand"][key]["estimated_reservation"],mode,origin)
                      for key,unit in ESTIMATE_KEYS)
    r=ResourceRequirements(
        RequirementBinding(measured.plan.plan_id,measured.placement.placement_id,mode,origin),
        (CPURequirement("cpu",scope,cpu),),(HostMemoryRequirement("ram",scope,ram),),
        (VRAMRequirement("vram",group.profile["device"]["uuid"],vram),),
        () if mode.startswith("fixture_") else None,
    )
    return PlacementEvidence(measured.plan.source.system,r,observations.prediction,group.sources)


def capacity(unit,value):
    # The offline node limits are held constant across evidence arms to isolate demand evidence.
    return ResourceEvidence(unit,EvidenceStatus.EXACT,ORIGIN,value=value,certified_lower=value,certified_upper=value)


def _key(binding):
    return tuple(binding[name] for name in ("workload_id","plan_id","gpu_configuration_id","placement_id"))


def trace_case(groups,data,design,scenario,order,rep,mode):
    exemplar=groups[0]
    place=exemplar.binding.placement
    device=exemplar.profile["device"]
    available=defaultdict(dict)
    catalog=[]
    records=[]
    for group in groups:
        if group.binding.placement.placement_id!=place.placement_id:
            raise ValueError("No replay transfer across physical placement IDs")
        model=group.profile["workload"]["model"]
        key=_key(group.binding.keys())
        available[model][group.binding.workload.key]=group.binding.workload
        catalog.append(PlanOption(group.binding.plan))
        records.append(_record(group,mode,data[key]))
    if any(len(values)!=1 for values in available.values()):
        raise ValueError("Exact model workloads and batch definitions must not change within the replay")
    node_id=place.nodes[0].node_id
    node=NodeResources(node_id,(GPUDevice(device["uuid"],device["sku"],capacity(Unit.VRAM_BYTES,device["vram_capacity_bytes"])),),
                       capacity(Unit.MILLICORES,scenario["cpu_millicores"]),
                       capacity(Unit.RAM_BYTES,scenario["ram_mib"]*MIB),(),ORIGIN)
    snapshot=ResourceSnapshot(0,place.topology_revision,(node,),())
    evidence=EvidenceCatalog(records)
    generator=CandidateGenerator(**design["search"])

    def provide(job):
        return generator.generate(job,catalog,snapshot,evidence)

    def job_for(owner,model):
        workload,=available[model].values()
        return Job(owner,workload,design["step_budget"],workload.source)

    label=f"{mode}-{scenario['id']}-{rep}"
    requests=tuple(Request(f"j{index}-{model}",model,design["step_budget"],0.) for index,model in enumerate(order))
    jobs={r.owner:job_for(r.owner,r.kind) for r in requests}
    probes=[]
    for model in sorted(available):
        probe=job_for(f"probe-{model}",model)
        probes.append(ForecastDemand(model,provide(probe).options))
    return TraceInput(f"{mode}/{scenario['id']}",label,snapshot,jobs,requests,provide,FragmentationEstimator(probes))


def validations(trace):
    expected={}
    audit={}
    for jid,job in trace.jobs.items():
        options=trace.provider(job).options
        expected[jid]=tuple(option.candidate_id for option in options)
        audit[jid]=[]
        for option in options:
            report=JointPlacementOptimizer.evaluate(option.allocation,trace.snapshot)
            req=option.allocation.requirements
            audit[jid].append({"candidate":option.candidate_id,"configuration":option.allocation.plan.strategy,
                               "plan_id":option.allocation.plan.plan_id,
                               "placement_id":option.allocation.placement.placement_id,
                               "seconds_per_step":option.iteration_seconds,"hard_status":report.status,
                               "issues":[asdict(issue) for issue in report.checks if issue.status!="PASS"],
                               "cpu":asdict(req.cpu[0].reserved),"ram":asdict(req.host_memory[0].peak),
                               "vram":asdict(req.vram[0].peak)})
    return expected,audit


def cohort_summary(metrics):
    groups=defaultdict(list)
    for row in metrics:
        groups[row["scenario"],row["policy"]].append(row)
    fields=("complete_mean_jct_seconds","complete_mean_wait_seconds","complete_makespan_seconds",
            "started_jobs","completed_jobs","cpu_reserved_fraction","ram_reserved_fraction","gpu_reserved_fraction",
            "scheduler_wall_ns")
    result={}
    for (name,policy),rows in groups.items():
        result.setdefault(name,{})[policy]={key:mean(values) if None not in (values:=[r[key] for r in rows]) else None
                                          for key in fields}
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(argv)
    d=json.loads(DESIGN.read_text(encoding="utf-8"))["E"]
    adapter=RealProfileAdapter([args.calibration/"h25_adapter_solo_projection.jsonl.gz"])
    groups=tuple(group for group in adapter.groups if group.phase=="SOLO")
    if not groups:
        raise ValueError("No measured solo calibration records")
    calibrated=json.loads((args.calibration/"resource_demand.json").read_text(encoding="utf-8"))
    data={_key(row["binding"]):row for row in calibrated if row["experiment"]=="A"}
    args.out.mkdir(parents=True,exist_ok=True)
    per_trace,per_job,comparisons,audits=[],[],[],[]
    config=policies()["HeraJoint"]
    shared_plans={}
    with gzip.open(args.out/"decisions.jsonl.gz","wb") as archive:
        for mode in MODES:
            for scenario in d["scenarios"]:
                for num,order in enumerate(d["orders"]):
                    trace=trace_case(groups,data,d,scenario,order,num,mode)
                    expected,audit=validations(trace)
                    plan_signature={job:tuple((entry["plan_id"],entry["placement_id"],entry["seconds_per_step"])
                                              for entry in options) for job,options in audit.items()}
                    case_key=(scenario["id"],num)
                    if shared_plans.setdefault(case_key,plan_signature)!=plan_signature:
                        raise ValueError("Evidence arms did not preserve the shared plans and measured timing")
                    audits.append({"mode":mode,"budget":scenario,"trace_id":trace.trace_id,"candidates":audit})
                    selection={(job,entry["candidate"]):entry for job,entries in audit.items() for entry in entries}
                    by_policy={}
                    for policy in POLICIES:
                        run=run_policy(trace,policy,config,expected)
                        run["data_class"]="MEASURED_PROFILE_SIMULATION"
                        run["evidence_mode"]=mode
                        if not mode.startswith("fixture_") and run["metrics"]["started_jobs"]:
                            raise ValueError("Deployment gate accepted an uncertified candidate")
                        json_line(archive,run)
                        by_policy[policy]=run
                        base={k:run[k] for k in ("data_class","scenario","trace_id","policy","termination","evidence_mode")}
                        per_trace.append({**base,**run["metrics"]})
                        for job in run["jobs"]:
                            chosen=selection.get((job["job"],job["selected_candidate_id"]),{})
                            per_job.append({**base,**job,"selected_configuration":chosen.get("configuration"),
                                            "selected_plan_id":chosen.get("plan_id"),
                                            "selected_placement_id":chosen.get("placement_id")})
                    comparisons.extend(paired(by_policy))
    write_csv(args.out/"trace_metrics.csv",per_trace)
    write_csv(args.out/"jobs.csv",per_job)
    write_csv(args.out/"paired.csv",comparisons)
    write_json(args.out/"admission.json",audits)
    write_json(args.out/"summary.json",{"data_class":"MEASURED_PROFILE_SIMULATION","runs":len(per_trace),
                                       "means":cohort_summary(per_trace),"design":d})
    print(f"{len(per_trace)} policy runs on {len(audits)} trajectories/evidence arms")


if __name__=="__main__":
    main()
