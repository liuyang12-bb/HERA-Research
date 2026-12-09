"""Frozen trace transformations and a small hard-gate inventory witness."""
from dataclasses import asdict
from itertools import groupby
import json

from benchmark.fixture import ROOT
from experiments.hera.h2_9_2.resource_replay import instance_on
from experiments.hera.h3_1.profiles import MANIFEST, import_profiles, inventory_and_trace
from experiments.hera.h3_1.run import views
from hera.ledger.indexed import IndexedResourceLedger
from hera.placement import JointPlacementOptimizer


FROZEN = ROOT / "experiments/hera/h3_2/frozen.json"


def inputs(config, frozen, works, condition):
    variant = frozen["research_inputs"].get(condition)
    if variant is None:
        return inventory_and_trace(config, works, condition)
    capacities = dict(config["capacities"])
    if "node_overrides" in variant:
        capacities[condition] = {**capacities[variant["base"]], "node_overrides": variant["node_overrides"]}
        return inventory_and_trace({**config, "capacities": capacities}, works, condition)
    snapshot, trace = inventory_and_trace(config, works, variant["base"])
    reversed_batches = [entry for _, batch in groupby(trace, key=lambda entry: entry.arrival)
                        for entry in reversed(tuple(batch))]
    return snapshot, reversed_batches


def feasibility_table(config, frozen):
    provider, works = import_profiles(config)
    snapshot, trace = inputs(config, frozen, works, "host-split")
    jobs = {kind: [entry.job for entry in trace if entry.kind == kind][:2] for kind in works}
    catalog = views(provider)["common"].catalog()
    bert, resnet = ((kind, 1) for kind in works)
    combos = [(item,) for kind in works for item in ((kind, 1), (kind, 2))]
    combos += [(bert, bert), (bert, resnet), (resnet, resnet)]
    rows = []
    for node in snapshot.nodes:
        for combo in combos:
            ledger = IndexedResourceLedger(snapshot)
            result = []
            allocated = {}
            for kind, count in combo:
                index = allocated.get(kind, 0)
                job = jobs[kind][index]
                allocated[kind] = index + 1
                template = next(t for t in catalog.for_job(job, pareto=False) if t.plan.gpu.count == count)
                with ledger.read() as state:
                    instance = instance_on(state, template, job, node)
                    report = JointPlacementOptimizer.evaluate(instance.allocation, state) if instance else None
                    result.append({"plan": template.plan.strategy, "status": report.status if report else "FAIL",
                                   "reasons": [asdict(c) for c in report.checks if c.status != "PASS"] if report
                                   else [{"subject": "GPU_SLOT"}]})
                    if report and report.status == "PASS":
                        ledger.reserve_and_commit(instance.allocation, instance.generation)
                        continue
                    break
            rows.append({"node": node.node_id, "offered": combo, "checks": result,
                         "feasible": len(result) == len(combo) and result[-1]["status"] == "PASS"})
    return {"data_class": "SYNTHETIC_FIXTURE", "rows": rows,
            "test": "same H3.1 checker on one node, successively reserving first plan for pair tests"}


if __name__ == "__main__":
    print(json.dumps(feasibility_table(json.loads((ROOT / MANIFEST).read_text(encoding="utf-8")),
                                       json.loads(FROZEN.read_text(encoding="utf-8"))), indent=2))
