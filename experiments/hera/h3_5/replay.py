"""Small, explicitly local HERA integration witness using validated solo timings."""
import argparse
from dataclasses import asdict
from math import ceil
from pathlib import Path

from adapters.budget import search_settings
from experiments.hera.h2_5.collect import write_json
from experiments.hera.h3_5.adapter import templates_for_device
from experiments.hera.h3_5.environment import load, MIB
from experiments.hera.h3_5.profiles import require
from hera.catalog import certified
from hera.ledger.indexed import IndexedResourceLedger
from hera.models import EvidenceSource, Job, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import GPUDevice, NodeResources, ResourceSnapshot
from hera.scheduler.scalable import NO_FRAGMENTATION, ScalableScheduler, Submission, replay
from hera.search.placement import PlacementTemplate


def reservation_example(profiles):
    """These units are local emulator assumptions, separate from OS quota readback."""
    contracts = {}
    for row in profiles:
        key, stats = row["binding"], row["stats"]
        cpu = stats["cpu_seconds_per_wall_second"]["max"]
        memory = stats["tree_rss_peak_bytes"]["max"]
        allocator = stats["gpu_reserved_peak_bytes"]["max"]
        require(all(value is not None and value>0 for value in (cpu, memory, allocator)),
                "The illustrative contract requires observed CPU rate, RSS and allocator coverage")
        contracts[key["plan_id"]] = {"data_class": "EXPLICIT_SIMULATION_RESERVATION",
            "observed_placement_id": key["placement_id"], "cpu_millicores": ceil(cpu*1000),
            "host_ram_bytes": memory, "vram_bytes": allocator,
            "basis": {"cpu_millicores": "Ceiling of largest observed average CPU seconds per second times 1000 as a simulated CPU rate",
                      "host_ram_bytes": "Largest observed sampled tree working set as a simulated memory claim",
                      "vram_bytes": "Largest observed PyTorch reserved bytes as a simulated allocator-only claim"}}
    return contracts


def demonstration(study):
    solo = [row for row in study["profiles"] if row["scope"]=="SOLO"]
    require(len(solo)==2 and len({r["device"]["uuid"] for r in solo})==1
            and {r["plan_name"] for r in solo}=={"normal","cpu-lean"}, "The witness requires both solo plans bound to one GPU")
    device = solo[0]["device"]
    source = EvidenceSource("SYNTHETIC_FIXTURE", "h35-one-device-witness", "H3.5 emulator capacity")
    gpu = GPUDevice(device["uuid"], device["sku"], certified(device["vram_capacity_bytes"], Unit.VRAM_BYTES, source))
    inventory = ResourceSnapshot(0, "h35-one-device-replay",
                  (NodeResources("n0",(gpu,),certified(8000,Unit.MILLICORES,source),
                                 certified(4096*MIB,Unit.RAM_BYTES,source),(),source),), ())
    strict = templates_for_device(solo, inventory, device["uuid"])
    physical = PlacementTemplate((("trainer","n0",(gpu,)),),())
    ledger = IndexedResourceLedger(inventory)
    strict_checks = {}
    with ledger.read() as state:
        for plans in strict.full.values():
            for plan in plans:
                job = Job("dry-check", plan.plan.workload, 30, source)
                candidate = plan.bind(job, physical.bind(plan, state), state)
                check = JointPlacementOptimizer.evaluate(candidate.allocation, state)
                strict_checks[plan.plan.strategy] = {"status": check.status, "checks": [
                    asdict(c) for c in check.checks if c.status != "PASS"]}
    contract = reservation_example(solo)
    emulated = templates_for_device(solo, inventory, device["uuid"], simulation=contract)
    (plans,) = emulated.full.values()
    settings = search_settings("deterministic_replay")
    scheduler = ScalableScheduler(inventory, emulated, (), settings, policy=NO_FRAGMENTATION, retain_candidate_outcomes=False)
    rows = [Submission(0, Job(f"job-{i}",plans[0].plan.workload,30,source)) for i in range(2)]
    summary, rounds, jobs = replay(scheduler, rows, horizon_seconds=150, retry_seconds=1, max_idle_retries=3)
    return {"data_class": "SINGLE_GPU_SERIAL_SIMULATION_WITH_MEASURED_SOLO_TIMINGS",
            "certified_deployment_dry_check": strict_checks, "reservation_contract": contract,
            "simulation_plan_mapping": {p.plan.plan_id: {"measured_plan_id": p.plan.source.revision,
                                                         "strategy":p.plan.strategy,"gpu_count":p.plan.gpu.count} for p in plans},
            "cohort": summary, "jobs": jobs, "rounds": rounds,
            "scope": "Two serial jobs on one modeled slot. No pair timing or co-placement effect is inferred."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out,demonstration(load(args.profiles)))


if __name__=="__main__":
    main()
