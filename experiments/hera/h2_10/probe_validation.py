"""Replay the four-node probe witness against concrete complete enumeration.

This file also runs as stdin from the untouched H2.9.2 checkout.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

from adapters.budget import search_settings
from experiments.hera.h2_8.fixture import probes
from experiments.hera.h2_9_2 import resource_replay
from experiments.hera.h2_9_2.resource_fixture import build
from experiments.hera.h2_9_2.run import DESIGN
from hera.ledger.indexed import IndexedResourceLedger
from hera.placement import JointPlacementOptimizer
from hera.scheduler.incremental_fragmentation import DemandIndex


def capture(spec):
    inventory, catalog, templates, works, trace = build(spec, "roomy")
    settings = search_settings("deterministic_replay")
    ledger = IndexedResourceLedger(inventory)
    for index, plan in enumerate(("cpu-wide", "ram-wide", "cpu-wide")):
        with ledger.read() as state:
            instance = resource_replay.instance_on(state, templates[plan], trace[index].job, inventory.nodes[index])
            ledger.reserve_and_commit(instance.allocation, state.generation)
    result = {"loss": {}, "roomy": {}}
    for exact in (False, True):
        label = "complete_gpu_reference" if exact else "default_probe"
        pool = probes(inventory, catalog, replace(settings, exact_gpu_sets=exact),
                      limit_per_plan=8, job_types=works.values())
        with ledger.read() as state:
            demands = DemandIndex(state, pool, 32)
            result["loss"][label] = {}
            for plan in ("ram-fast", "ram-lean", "ram-wide"):
                instance = resource_replay.instance_on(state, templates[plan], trace[3].job, inventory.nodes[3])
                report = JointPlacementOptimizer.evaluate(instance.allocation, state)
                if report.status != "PASS":
                    raise RuntimeError("The probe witness needs three genuinely feasible trial allocations")
                result["loss"][label][plan] = demands.marginal_loss(instance, report.claims, 64)[0]

        def variant(snapshot, catalog, cfg, **kwargs):
            return probes(snapshot, catalog, replace(cfg, exact_gpu_sets=exact), **kwargs)

        with patch.object(resource_replay, "probes", variant):
            replay = resource_replay.run(spec, "roomy", "hera")
        case = {key: replay["metrics"][key]["value"] for key in ("mean_jct", "makespan", "completed_jobs")}
        result["roomy"][label] = {**case, "claims_at_end": replay["claims_at_end"],
                                 "double_gpu": sum(row["allocation"]["gpu_count"] == 2 for row in replay["jobs"]),
                                 "jobs": replay["jobs"]}

    with ledger.read() as state:
        accepted = resource_replay.instance_on(state, templates["ram-fast"], trace[3].job, inventory.nodes[3])
        ledger.reserve_and_commit(accepted.allocation, state.generation)
        actual = {}
        for index, plan in ((4, "cpu-lean"), (6, "ram-lean")):
            witness = resource_replay.instance_on(state, templates[plan], trace[index].job, inventory.nodes[3])
            actual[plan] = {"gpu": witness.allocation.placement.nodes[0].ranks[0].gpu_id,
                            "status": JointPlacementOptimizer.evaluate(witness.allocation, state).status}
    result["hard_gate_after_ram_fast"] = actual
    return result


if __name__ == "__main__":
    frozen = json.loads(DESIGN.read_text(encoding="utf-8"))["common"]
    Path(sys.argv[1]).write_text(json.dumps(capture(frozen), indent=2) + "\n", encoding="utf-8", newline="\n")
