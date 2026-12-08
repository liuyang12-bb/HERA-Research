"""Read real calibration records and replay a fully separated, isolated one-GPU fixture."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from statistics import mean

from experiments.hera.h2_3.fixtures import Request, TraceInput, policies
from experiments.hera.h2_3.run_evaluation import json_line, write_csv, write_json
from experiments.hera.h2_4.run_replay import POLICIES, paired, run_policy
from hera.candidates import CandidateGenerator
from hera.models import EvidenceSource, EvidenceStatus, Job, ResourceEvidence, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot
from hera.scheduler import ForecastDemand, FragmentationEstimator

from .real_adapter import FIXTURE_SOURCE, RealProfileAdapter


DESIGN = Path(__file__).with_name("replay_contract.json")
ORIGIN = EvidenceSource(FIXTURE_SOURCE,"h2.5-v1","experiments/hera/h2_5/replay_contract.json")


def _supply(unit,val):
    if val is None:
        return ResourceEvidence.unknown(unit,ORIGIN,"No deployment capacity certified by measured profile")
    return ResourceEvidence(unit,EvidenceStatus.EXACT,ORIGIN,val,val,val)


def build_trace(adapter, groups, design, scenario, sequence, *, strict):
    # Measurements are tied to this exact physical mapping; inventing a second node would break binding.
    placement_ids = {group.binding.placement.placement_id for group in groups}
    if len(placement_ids)!=1:
        raise ValueError("Replay requires a single identical measured solo placement")
    exemplar = groups[0]
    place,device = exemplar.binding.placement,exemplar.profile["device"]
    node_id = place.nodes[0].node_id
    vram = _supply(Unit.VRAM_BYTES,None if strict else device["vram_capacity_bytes"])
    core = _supply(Unit.MILLICORES,None if strict else scenario["cpu_millicores"])
    ram = _supply(Unit.RAM_BYTES,None if strict else scenario["ram_mib"]*2**20)
    node = NodeResources(node_id,(GPUDevice(device["uuid"],device["sku"],vram),),core,ram,(),ORIGIN)
    snapshot = ResourceSnapshot(0,place.topology_revision,(node,),())
    available = defaultdict(dict)
    for group in groups:
        available[group.profile["workload"]["model"]][group.binding.workload.key] = group.binding.workload
    if any(len(values)!=1 for values in available.values()):
        raise ValueError("Pick an exact workload revision and batch before replay")
    catalog,evidence = adapter.get_catalog(gpu_sku=device["sku"],gpu_uuid=device["uuid"],
                                            fixture=None if strict else ORIGIN)
    generator = CandidateGenerator(**design["search"])

    def provider(job):
        return generator.generate(job,catalog,snapshot,evidence)

    def job_for(owner,model):
        if model not in available:
            raise ValueError(f"Profile set has no complete {model} solo test")
        workload, = available[model].values()
        return Job(owner,workload,design["step_budget"],workload.source)

    jobs,requests = {},[]
    scenario_id = "strict_observation_only" if strict else scenario["id"]
    trace_id = f"{scenario_id}-{sequence['id']}"
    for index,(model,when) in enumerate(sequence["arrivals"]):
        owner = f"{trace_id}-job{index}"
        jobs[owner] = job_for(owner,model)
        requests.append(Request(owner,model,design["step_budget"],when))
    forecast = []
    # The forecast is defined by the independently calibrated model catalog, not arrival outcomes.
    for model in sorted(available):
        probe = job_for(f"probe-{model}",model)
        forecast.append(ForecastDemand(model,provider(probe).options))
    trace = TraceInput(scenario_id,trace_id,snapshot,jobs,tuple(requests),provider,FragmentationEstimator(forecast))
    return trace


def report_checks(trace):
    options = {key:trace.provider(job).options for key,job in trace.jobs.items()}
    expected = {key:tuple(option.candidate_id for option in values) for key,values in options.items()}
    checks = {}
    for owner,values in options.items():
        checks[owner] = []
        for choice in values:
            result = JointPlacementOptimizer.evaluate(choice.allocation,trace.snapshot)
            data = choice.allocation
            checks[owner].append({
                "candidate_id":choice.candidate_id,"configuration":data.plan.strategy,
                "workload_id":data.plan.workload.key,"plan_id":data.plan.plan_id,
                "placement_id":data.placement.placement_id,"gpu_configuration_id":data.plan.gpu.configuration_id,
                "iteration_seconds":choice.iteration_seconds,"hard_status":result.status,
                "cpu_demand":asdict(data.requirements.cpu[0].reserved),"host_demand":asdict(data.requirements.host_memory[0].peak),
                "vram_demand":asdict(data.requirements.vram[0].peak),
                "issues":[asdict(item) for item in result.checks if item.status!="PASS"],
            })
    return expected,checks


def aggregate(runs):
    numeric = ("complete_mean_wait_seconds","complete_mean_jct_seconds","complete_makespan_seconds","gpu_reserved_fraction",
               "cpu_reserved_fraction","ram_reserved_fraction","scheduler_wall_ns","started_jobs","completed_jobs")
    result = {}
    for scope in sorted({row["scenario"] for row in runs}):
        totals = {}
        for policy in POLICIES:
            selected = [row for row in runs if row["scenario"]==scope and row["policy"]==policy]
            totals[policy] = {key:mean(values) if None not in (values:=[r[key] for r in selected]) else None
                              for key in numeric}
            totals[policy]["runs"] = len(selected)
        result[scope] = totals
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",nargs="+",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args(argv)
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True,exist_ok=True)
    adapter = RealProfileAdapter(args.profiles)
    solo = [group for group in adapter.groups if group.phase=="SOLO" and group.profile["workload"]["model"] in
            {"resnet18_cifar","mobilenet_v2_cifar"}]
    if not solo:
        raise ValueError("Replay requires real CNN solo measurements")
    config = policies()["HeraJoint"]
    cases = [(None,design["traces"][0],True)]
    cases.extend((scenario,sequence,False) for scenario in design["scenarios"] for sequence in design["traces"])
    trace_metrics, jobs, pairs, admission = [],[],[],[]
    with gzip.open(args.out/"decisions.jsonl.gz","wb") as stream:
        for scenario,sequence,strict in cases:
            trace = build_trace(adapter,solo,design,scenario,sequence,strict=strict)
            expected,checks = report_checks(trace)
            admission.append({"trace":trace.trace_id,"data_class":design["data_class"],"strict":strict,
                              "budget":scenario,"candidates":checks})
            matrix = {}
            for name in POLICIES:
                row = run_policy(trace,name,config,expected)
                row["data_class"] = design["data_class"]
                row["evidence_mode"] = "OBSERVATIONS_ONLY" if strict else FIXTURE_SOURCE
                row["resource_budget"] = scenario
                json_line(stream,row)
                matrix[name] = row
                meta = {key:row[key] for key in ("data_class","scenario","trace_id","policy","termination","evidence_mode")}
                trace_metrics.append({**meta,**row["metrics"]})
                jobs.extend({**meta,**entry} for entry in row["jobs"])
            pairs.extend(paired(matrix))
    write_csv(args.out/"trace_metrics.csv",trace_metrics)
    write_csv(args.out/"jobs.csv",jobs)
    write_csv(args.out/"paired.csv",pairs)
    write_json(args.out/"admission.json",admission)
    write_json(args.out/"summary.json",{"data_class":design["data_class"],"trace_count":len(cases),
                                       "means":aggregate(trace_metrics),"design":design})
    print(f"Paired replay of {len(cases)} traces, {len(trace_metrics)} policy runs; strict observation gate included")


if __name__ == "__main__":
    main()
