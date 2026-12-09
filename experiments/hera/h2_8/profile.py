"""Measure the unchanged H2.7 path and the legacy exact fragmentation estimator."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import inspect
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter_ns, process_time_ns
import tracemalloc
from unittest.mock import patch

from experiments.hera.h2_7.model import DESIGN, calibrate, read_groups
from experiments.hera.h2_7.policies import PlacementPolicy
from experiments.hera.h2_7.replay import Case, Inputs, execute
from hera.candidates import CandidateGenerator, EvidenceCatalog, GeneratedCandidate
from hera.ledger import NodeResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.scheduler import ForecastDemand, FragmentationEstimator, Scheduler


CASES = (
    ("reference", 4, 8, 4), ("jobs", 4, 2, 4), ("jobs", 4, 24, 4),
    ("nodes", 2, 8, 4), ("nodes", 16, 8, 4),
    ("probes", 4, 8, 1), ("probes", 4, 8, 16),
)
STAGES = ("Profile Lookup", "Candidate Generation", "Candidate Deduplication", "Pareto Pruning",
          "Node Filtering", "GPU Placement Enumeration", "Feasibility Checking", "Fragmentation Observation",
          "Marginal Fragmentation Evaluation", "Candidate Ranking", "Resource Reservation",
          "Complete Scheduling Round", "Legacy Full Ledger Construction")


def clocks():
    return perf_counter_ns(), process_time_ns()


class Recorder:
    def __init__(self):
        self.samples = defaultdict(list)
        self.mode = "h2.7"

    def record(self, label, start, before=None, after=None):
        wall,cpu = clocks()
        self.samples[label].append({"wall_ns":wall-start[0],"cpu_ns":cpu-start[1],"in":before,"out":after,"mode":self.mode})

    def wrap(self, label, target, inputs, outputs):
        @wraps(target)
        def measured(*args, **kwargs):
            n = inputs(args,kwargs)
            started = clocks()
            value = target(*args,**kwargs)
            self.record(label,started,n,outputs(value))
            return value
        return measured

    def summary(self):
        def stats(values):
            ordered = sorted(values)
            if not ordered:
                return None
            def pct(q):
                return ordered[max(0,ceil(len(ordered)*q)-1)]
            return {"total":sum(values),"p50":pct(.5),"p95":pct(.95),"p99":pct(.99),
                    "max":ordered[-1],"mean":mean(values)}
        return {name:{"calls":len(rows),"wall_ns":stats([r["wall_ns"] for r in rows]),
                      "cpu_ns":stats([r["cpu_ns"] for r in rows]),
                      "candidate_in":stats([r["in"] for r in rows if r["in"] is not None]),
                      "candidate_out":stats([r["out"] for r in rows if r["out"] is not None])}
                for name in STAGES if (rows:=self.samples.get(name,[])) or name in STAGES}


def _placement_timer(rec):
    original = JointPlacementOptimizer.propose
    lines, at = inspect.getsourcelines(original)
    filter_start = at+next(i for i,l in enumerate(lines) if "occupied =" in l)
    enumerate_start = at+next(i for i,l in enumerate(lines) if "visit(0, set())" in l)

    def measured(self, plan, snapshot, intent, **kwargs):
        phase = {}

        def local(frame, event, value):
            if event=="line" and frame.f_lineno==filter_start:
                phase["filter"] = clocks()
            elif event=="line" and frame.f_lineno==enumerate_start:
                rec.record("Node Filtering",phase.pop("filter"),len(snapshot.nodes),
                           sum(len(v) for v in frame.f_locals["choices"].values()))
                phase["enum"] = clocks()
            return local

        def dispatch(frame,event,value):
            return local if frame.f_code is original.__code__ and event=="call" else None

        previous = sys.gettrace()
        sys.settrace(dispatch)
        try:
            result=original(self,plan,snapshot,intent,**kwargs)
        finally:
            sys.settrace(previous)
        if "enum" in phase:
            rec.record("GPU Placement Enumeration",phase["enum"],result.explored_branches,len(result.placements))
        if "filter" in phase:
            rec.record("Node Filtering",phase["filter"],len(snapshot.nodes),0)
        return result
    return measured


def sample(axis, nodes, jobs, probes, cfg, curves):
    rec=Recorder()
    get_n=lambda a,k: None
    unit=lambda a,k: 1
    nlist=lambda result: len(result)
    nil=lambda result: None
    tracemalloc.start()
    with ExitStack() as stack:
        def track(cls, attr, name, sizes=unit, outputs=nil, *, static=False):
            old=getattr(cls,attr)
            wrap=rec.wrap(name,old,sizes,outputs)
            stack.enter_context(patch.object(cls,attr,staticmethod(wrap) if static else wrap))

        track(EvidenceCatalog,"resolve","Profile Lookup",outputs=nlist)
        track(CandidateGenerator,"generate","Candidate Generation",lambda a,k:len(a[2]),lambda x:len(x.options))
        track(GeneratedCandidate,"__post_init__","Candidate Deduplication",outputs=lambda x:1)
        track(JointPlacementOptimizer,"evaluate","Feasibility Checking",outputs=lambda x:int(x.status=="PASS"),static=True)
        track(PlacementPolicy,"rank","Candidate Ranking",lambda a,k:len(a[3]),nlist)
        track(NodeResourceLedger,"reserve","Resource Reservation",outputs=lambda x:1)
        track(NodeResourceLedger,"__init__","Legacy Full Ledger Construction",lambda a,k:len(a[1].allocations))
        track(Scheduler,"schedule","Complete Scheduling Round",lambda a,k:len(a[2]),nlist)
        track(FragmentationEstimator,"observe","Fragmentation Observation",lambda a,k:len(a[0].pool),lambda x:len(x.available))
        track(FragmentationEstimator,"marginal_loss","Marginal Fragmentation Evaluation",lambda a,k:len(a[0].pool))
        stack.enter_context(patch.object(JointPlacementOptimizer,"propose",_placement_timer(rec)))
        before=clocks()
        inp=Inputs(cfg,curves,Case("h2.8-profile","mixed","high",28001,nodes=nodes,cards=2),count=jobs)
        metrics,_,_=execute(inp,cfg,"HERA",details=False)
        legacy_path_end=clocks()
        rec.mode="legacy_exact_probe_counterfactual"
        all_options=tuple(inp.pools.values())
        pool=[ForecastDemand(f"probe-{i}",all_options[i % len(all_options)].options[:4]) for i in range(probes)]
        original=FragmentationEstimator(pool)
        obs=original.observe(inp.inventory)
        candidates=[o for o in all_options[0].options if JointPlacementOptimizer.evaluate(o.allocation,inp.inventory).status=="PASS"]
        for option in candidates[:min(6,len(candidates))]:
            original.marginal_loss(option,inp.inventory,obs)
        peak=tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"axis":axis,"nodes":nodes,"jobs":jobs,"probes":probes,"completed":metrics["completed"],"peak_python_bytes":peak,
            "h27_instrumented_wall_ns":legacy_path_end[0]-before[0],"h27_instrumented_cpu_ns":legacy_path_end[1]-before[1],
            "summary":rec.summary(),"raw":dict(rec.samples)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(DESIGN.read_text(encoding="utf-8"))
    curves=calibrate(read_groups(cfg),cfg)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8",newline="\n") as stream:
        for settings in CASES:
            row=sample(*settings,cfg,curves)
            stream.write(json.dumps(row,separators=(",",":"))+"\n")
            stream.flush()
            print(settings,row["completed"],flush=True)


if __name__=="__main__":
    main()
