"""Run the fixed H2.7 cluster-placement matrix on CPU."""

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path

from experiments.hera.h2_3.run_evaluation import json_line, write_csv, write_json
from experiments.hera.h2_5.real_adapter import _bind_profile
from hera.models import AllocationCandidate, Job, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot

from .metrics import pairs, summary
from .model import ASSUMPTIONS, DESIGN, ROOT, SIMULATION, _source, calibrate, exact, read_groups
from .policies import knees
from .replay import POLICIES, Case, Inputs, execute, structural_check


def strict_reference(cfg, groups):
    proof = []
    for group in groups:
        physical = group.binding
        row = group.profile
        place = physical.placement
        device = row["device"]
        source = _source(cfg,"strict_reference_capacity_for_check_only")
        node = NodeResources(place.nodes[0].node_id,
                             (GPUDevice(device["uuid"],device["sku"],exact(Unit.VRAM_BYTES,device["vram_capacity_bytes"],source)),),
                             exact(Unit.MILLICORES,row["environment"]["logical_cpus"]*1000,source),
                             exact(Unit.RAM_BYTES,row["environment"]["host_ram_bytes"],source),(),source)
        snapshot = ResourceSnapshot(0,place.topology_revision,(node,),())
        job = Job("strict-reference",physical.workload,1,physical.workload.source)
        option = AllocationCandidate(job,physical.plan,place,_bind_profile(group,None).requirements)
        report = JointPlacementOptimizer.evaluate(option,snapshot)
        if report.status != "UNKNOWN":
            raise ValueError("H2.6 physical deployment evidence was improperly certified")
        proof.append({**physical.keys(),"configuration":row["plan"]["name"],"status":report.status,
                      "issues":[{"code":c.code,"subject":c.subject,"reason":c.reason} for c in report.checks if c.status != "PASS"]})
    return proof


def cases(cfg, primary, groups):
    for condition in cfg["resource_conditions"]:
        for load in cfg["workloads"]["gaps_seconds"]:
            for seed in cfg["seed_list"]:
                yield Case("main",condition,load,seed),primary
    large = cfg["scale_out"]
    for b in large["conditions"]:
        for seed in large["seeds"]:
            yield Case("scale_out",b,large["load"],seed,large["nodes"],large["gpus_per_node"],large["template_factor"]),primary
    time = cfg["time_scale"]
    for budget,load,seed in time["cases"]:
        for factor in time["factors"]:
            yield Case("time_scale",budget,load,seed,scale=factor),primary
    sweep = cfg["sensitivity"]
    variations = {"heldout_time":calibrate(groups,cfg,heldout=True)}
    variations.update({f"ram_headroom_{n:.2f}":calibrate(groups,cfg,headroom=n) for n in sweep["ram_headrooms"]})
    for mode,curve in variations.items():
        for budget in sweep["conditions"]:
            for seed in sweep["seeds"]:
                yield Case(mode,budget,sweep["load"],seed),curve


def choice_signature(rows, scale):
    return [
        (row["job"],row["status"],row["modeled_plan_id"],row["modeled_placement_id"],row["node"],row["gpu"],
         *(None if row[key] is None else row[key]/scale for key in ("arrival_seconds","start_seconds","completion_seconds")))
        for row in rows
    ]


def manifest_for(cfg, groups, out, all_cases):
    conditions = {(case.condition,case.nodes,case.cards,case.template_factor):curves for case,curves in all_cases
                  if case.mode in ("main","scale_out")}
    rows = [structural_check(cfg,curves,Case("structural",budget,"high",cfg["development_seed"],nodes,cards,factor))
            for (budget,nodes,cards,factor),curves in conditions.items()]
    for row in rows:
        expected = {"cpu_tight":{"CPU"},"ram_tight":{"HOST_RAM"},"mixed":{"CPU","HOST_RAM"}}.get(row["condition"],set())
        if row["nodes"]==2 and expected != row["host_contention_witnesses"].keys():
            raise ValueError(f"Frozen budget does not isolate the intended host constraints in {row['condition']}")
    write_json(out/"preflight.json",{"structural":rows,"original_reference":strict_reference(cfg,groups)})


def run(out, *, development=False):
    cfg = json.loads(DESIGN.read_text(encoding="utf-8"))
    groups = read_groups(cfg)
    primary = calibrate(groups,cfg)
    if development:
        first = Case("development","mixed","high",cfg["development_seed"])
        print(json.dumps(structural_check(cfg,primary,first),ensure_ascii=False))
        inp = Inputs(cfg,primary,first,count=10)
        for name in POLICIES:
            print(json.dumps(execute(inp,cfg,name,details=False)[0],ensure_ascii=False))
        return None
    out.mkdir(parents=True,exist_ok=True)
    all_cases = tuple(cases(cfg,primary,groups))
    manifest_for(cfg,groups,out,all_cases)
    print("Physical UNKNOWN preservation and modeled structural checks passed",flush=True)
    bank = {}
    source_modes = {}
    all_metrics, all_jobs, comparisons, scale_checks = [], [], [], []
    base_signatures = {}
    with ExitStack() as stack:
        inputs = stack.enter_context(gzip.open(out/"trace_inputs.jsonl.gz","wb"))
        decisions = stack.enter_context(gzip.open(out/"decisions.jsonl.gz","wb"))
        for index,(case,curve) in enumerate(all_cases,1):
            inp = Inputs(cfg,curve,case)
            bank.setdefault(inp.inventory.topology_revision,{
                "topology_revision":inp.inventory.topology_revision,"budgets":inp.budgets,
                "modeled_placements":list(inp.catalog.positions.values()),
            })
            source_modes.setdefault(case.mode,[c.descriptor() for c in curve])
            json_line(inputs,inp.manifest())
            matrix = {}
            for name in POLICIES:
                metrics,jobs,decision = execute(inp,cfg,name)
                matrix[name] = metrics
                key = (case.condition,case.load,case.seed,name)
                if case.mode == "main":
                    base_signatures[key] = choice_signature(jobs,1)
                elif case.mode == "time_scale":
                    same = base_signatures[key] == choice_signature(jobs,case.scale)
                    scale_checks.append({"case":case.label,"policy":name,"identical_choices_and_scaled_intervals":same})
                    if not same:
                        raise ValueError(f"Time-scale invariance failed on {case.label}/{name}")
                all_metrics.append(metrics)
                all_jobs.extend(jobs)
                json_line(decisions,decision)
            comparisons.extend(pairs(matrix))
            if index%10==0 or index==len(all_cases):
                print(f"{index}/{len(all_cases)} trace cases",flush=True)
    write_csv(out/"trace_metrics.csv",all_metrics)
    write_csv(out/"jobs.csv",all_jobs)
    write_csv(out/"paired.csv",comparisons)
    for curve in primary:
        if curve.plan.plan_id == curve.observation.binding.plan.plan_id:
            raise ValueError("Modeled plan reused the physical plan ID")
    write_json(out/"profile_model.json",{
        "data_class":SIMULATION,"design":json.loads(DESIGN.read_text(encoding="utf-8")),
        "assumptions":ASSUMPTIONS,"physical_archive_sha256":sha256((ROOT/cfg["profile_archive"]).read_bytes()).hexdigest(),
        "knee":{name:{"target_plan":target.plan.plan_id,"configuration":target.configuration,
                      "step_seconds":target.seconds,"threshold_seconds":threshold}
                for name,(target,threshold) in knees(primary,cfg["knee_relative"]).items()},
        "modeled_topologies":list(bank.values()),"profiles_by_mode":source_modes,
    })
    counts = Counter(m["mode"] for m in all_metrics)
    result = summary(comparisons,all_metrics,cfg)
    result.update({"policy_runs":dict(counts),"trace_cases":len(all_cases),"submitted_job_records":len(all_jobs),
                   "time_scale_checks":scale_checks,"terminations":dict(Counter(m["termination"] for m in all_metrics))})
    write_json(out/"summary.json",result)
    print(f"{len(all_metrics)} policy runs; {len(all_jobs)} submitted job records",flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("experiments/hera/h2_7/results/cluster"))
    parser.add_argument("--development",action="store_true")
    cli = parser.parse_args(argv)
    run(cli.out,development=cli.development)


if __name__=="__main__":
    main()
