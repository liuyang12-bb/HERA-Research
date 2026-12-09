"""Deterministic heterogeneous synthetic inventory. No training measurement is implied."""

from dataclasses import replace
import json
from pathlib import Path
import random

from hera.candidates import GeneratedCandidate
from hera.catalog import CandidateCatalog, CandidateTemplate, RankEnvelope, certified
from hera.index import NodeResourceIndex
from hera.ledger.indexed import ResourceStateSummary
from hera.models import (BatchSemantics, EvidenceSource, ExecutionPlan, GPUConfiguration, GPUGroup, Job,
                         LinkKind, OffloadTarget, Parallelism, Unit, WorkloadFingerprint)
from hera.models.workload import identity
from hera.resources import BandwidthDomain, GPUDevice, NodeResources, NUMADomain, ResourceSnapshot
from hera.scheduler import ForecastDemand
from hera.scheduler.scalable import Submission
from hera.search.budget import SearchBudgetManager
from hera.search.placement import PlacementAudit, placements


ROOT=Path(__file__).parent
SOURCE=EvidenceSource("SYNTHETIC_FIXTURE","h28-v1","experiments/hera/h2_8/fixture.py")
GIB=2**30
SKUS=("sim-A","sim-B","sim-C")


def stored_design():
    return json.loads((ROOT/"benchmark_design.json").read_text(encoding="utf-8"))


def make_inventory(num_nodes, cards, condition):
    cpu_base,ram_base=stored_design()["resources"][condition]
    nodes=[]
    links=[]
    for i in range(num_nodes):
        node=f"n{i:04d}"
        sku=SKUS[i%len(SKUS)]
        cpu=cpu_base+(i%5)*700
        ram=ram_base+(i%4)*6
        cpu_halves=(cpu//2,cpu-cpu//2)
        ram_halves=(ram//2,ram-ram//2)
        numa=tuple(NUMADomain(f"d{j}",certified(cpu_halves[j],Unit.MILLICORES,SOURCE),
                              certified(ram_halves[j]*GIB,Unit.RAM_BYTES,SOURCE)) for j in range(2))
        for j in range(2):
            links.append(BandwidthDomain(f"{node}/pcie{j}",LinkKind.PCIE,
                                         certified((12+(i+j)%3)*GIB,Unit.BYTES_PER_SECOND,SOURCE),(node,)))
        inventory=tuple(GPUDevice(f"{node}/g{j}",sku,certified((24+(i%3)*8)*GIB,Unit.VRAM_BYTES,SOURCE),
                                  f"d{j%2}",f"{node}/pcie{j%2}") for j in range(cards))
        nodes.append(NodeResources(node,inventory,certified(cpu,Unit.MILLICORES,SOURCE),
                                   certified(ram*GIB,Unit.RAM_BYTES,SOURCE),numa,SOURCE))
    for i in range(0,num_nodes,9):
        pod=tuple(n.node_id for n in nodes[i:i+9])
        links.append(BandwidthDomain(f"pod{i//9}",LinkKind.NETWORK,
                                     certified(35*GIB,Unit.BYTES_PER_SECOND,SOURCE),pod))
    return ResourceSnapshot(0,f"synthetic-{condition}-{num_nodes}x{cards}",tuple(nodes),tuple(links))


def workload(index):
    return WorkloadFingerprint(f"synthetic-model-{index}",identity("graph",1,index),
                               f"NCHW:32x3x{128+index*16}x{128+index*16}","fp32","sgd",
                               "h28-synthetic-runtime@1",SOURCE)


def template(work,sku,cards,cpu,ram,seconds,*,roles=1,pcie=True,name=None):
    labels=tuple(f"r{i}" for i in range(roles))
    gpu=GPUConfiguration(tuple(GPUGroup(role,sku,cards) for role in labels),"same-sku-pod")
    topology=(LinkKind.PCIE,) if pcie else ()
    if roles>1:
        topology+= (LinkKind.NETWORK,)
    name=name or f"{work.model_revision}-{sku}-{cards}-{cpu}-{ram}-{seconds}"
    plan=ExecutionPlan(work,gpu,BatchSemantics(32,16,2),Parallelism(1,1,cards*roles),"synthetic","v1",
                       identity("partition",1,cards,roles),identity("runtime",1,name),name,SOURCE,
                       offload_target=OffloadTarget.HOST if pcie else OffloadTarget.NONE,
                       required_link_kinds=topology)
    descriptors=tuple(RankEnvelope(role,certified(cpu,Unit.MILLICORES,SOURCE),
                       certified(ram*GIB,Unit.RAM_BYTES,SOURCE),certified(9*GIB,Unit.VRAM_BYTES,SOURCE),
                       certified(2*GIB,Unit.BYTES_PER_SECOND,SOURCE) if pcie else None,True) for role in labels)
    return CandidateTemplate(plan,descriptors,certified(seconds,Unit.SECONDS_PER_STEP,SOURCE),
                             certified(4*GIB,Unit.BYTES_PER_SECOND,SOURCE) if roles>1 else None)


def fixture(num_nodes,cards,jobs,condition,seed,*,gang=False):
    rng=random.Random(seed)
    snapshot=make_inventory(num_nodes,cards,condition)
    jobs_types=tuple(workload(j) for j in range(6))
    templates=[]
    for i,work in enumerate(jobs_types):
        for sku in SKUS:
            speed=1.0+(.10*((SKUS.index(sku)+i)%3))
            g=1 if i<4 or cards<2 else 2
            if gang and i==0:
                shapes=((1,2),)
            else:
                shapes=((g,1),)
            for gpu,roles in shapes:
                for cpu,ram,time in ((3100,16,.15),(1600,23,.175),(1800,10,.195),(2600,26,.24)):
                    templates.append(template(work,sku,gpu,cpu+i*100,ram,speed*time,roles=roles))
    catalog=CandidateCatalog(templates)
    submissions=[]
    now=0
    for j in range(jobs):
        if j%8==0:
            now+=rng.randrange(2,7)
        work=jobs_types[rng.randrange(len(jobs_types))]
        submissions.append(Submission(now,Job(f"job{j:05d}",work,rng.randrange(40,161),SOURCE),rng.randrange(3)))
    return snapshot,catalog,tuple(submissions)


def probes(snapshot,catalog,settings,*,limit_per_plan,job_types):
    """Freeze the synthetic demand pool once, before any arrivals or reservation."""
    state=ResourceStateSummary(snapshot)
    profiles=tuple(t for plans in catalog.full.values() for t in plans)
    known=replace(settings,max_nodes_per_candidate=limit_per_plan,max_placements_per_plan=limit_per_plan,
                  max_candidates_per_job=None,max_candidate_evaluations_per_round=None,per_job_search_budget_ms=None,
                  scheduling_round_budget_ms=None,max_branches_per_plan=limit_per_plan*8,indexed_nodes=True)
    index=NodeResourceIndex(state,profiles)
    pool=[]
    for work in job_types:
        job=Job(f"probe-{work.key[-10:]}",work,1,SOURCE)
        alternatives=[]
        exchangeable=set()
        gaps=set()
        for template in catalog.for_job(job):
            if template.seconds is None:
                gaps.add("PROBE_PERFORMANCE_UNKNOWN")
                continue
            audit=PlacementAudit()
            budget=SearchBudgetManager(known).start_job()
            use_equivalence=not known.exact_gpu_sets and template.allowed_placements is None
            for proposed in placements(template,index,budget,audit):
                candidate=template.bind(job,proposed.bind(template,state),state)
                if candidate:
                    option=GeneratedCandidate(candidate.allocation,candidate.prediction(),(SOURCE,))
                    alternatives.append(option)
                    if use_equivalence:
                        exchangeable.add(option.candidate_id)
            gaps.update(audit.truncation - ({"GPU_ID_EQUIVALENCE"} if use_equivalence else set()))
            gaps.update(budget.reasons)
            if len(template.plan.gpu.groups)>1:
                # The bounded topology search emits one route per placement.
                gaps.add("NETWORK_ROUTE_COVERAGE")
        if alternatives or gaps:
            pool.append(ForecastDemand(job.job_id,tuple(alternatives),
                                      equivalent_candidate_ids=frozenset(exchangeable),coverage_gaps=frozenset(gaps)))
    return tuple(pool)
