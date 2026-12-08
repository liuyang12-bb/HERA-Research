"""Preregistered inputs for an isolated SYNTHETIC_FIXTURE comparison."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import random

from experiments.hera.h2_2.fixtures import GIB, GENERATOR, Recipe, build_job, certified, inventory
from experiments.hera.h2_2.run_replay import ORDER_SEEDS, arrival_orders
from experiments.hera.h2_2.fixtures import scenario
from hera.models import Unit
from hera.resources import ResourceSnapshot
from hera.scheduler import ForecastDemand, FragmentationEstimator, JobSubmit, SchedulerConfig


ROOT = Path(__file__).resolve().parents[3]
DESIGN_FILE = Path(__file__).with_name("design.json")
DESIGN = json.loads(DESIGN_FILE.read_text(encoding="utf-8"))
DATA_CLASS = DESIGN["data_class"]
MAIN = ("Sequential", "HeraJoint")
ABLATIONS = tuple(DESIGN["ablation_overrides"])
TARGET = DESIGN["target_node"]


@dataclass(frozen=True, slots=True)
class Request:
    owner: str
    kind: str
    steps: int
    arrival_seconds: float


@dataclass(frozen=True, slots=True)
class TraceInput:
    scenario: str
    trace_id: str
    snapshot: ResourceSnapshot
    jobs: dict
    requests: tuple[Request, ...]
    provider: object
    forecast: FragmentationEstimator

    def submits(self):
        return tuple(JobSubmit(request.arrival_seconds, self.jobs[request.owner]) for request in self.requests)


def policies():
    base = SchedulerConfig.read(ROOT / DESIGN["baseline_config"])
    configs = {"Sequential": None, "GPUOnly": None, "HeraJoint": base}
    configs.update({name: replace(base, weights=replace(base.weights, **overrides))
                    for name, overrides in DESIGN["ablation_overrides"].items()})
    return configs


def old_inputs():
    for name in DESIGN["legacy_scenarios"]:
        snapshot, jobs, provider, forecast = scenario(name)
        for index, order in enumerate(arrival_orders(jobs, ORDER_SEEDS[name])):
            requests = tuple(Request(owner, owner, jobs[owner].remaining_optimizer_steps, float(i))
                             for i, owner in enumerate(order))
            yield TraceInput(name, f"{name}-{index:02d}", snapshot, jobs, requests, provider, forecast)


def _requests(condition):
    spec = DESIGN["conditions"][condition]
    design = DESIGN["design"]
    rng = random.Random(spec["seed"])
    signatures = set()
    for trace_index in range(design["traces_per_condition"]):
        while True:
            kinds = {
                "focus-a": rng.choice(spec["focus_pool"]),
                "focus-b": rng.choice(spec["focus_pool"]),
                "peer-a": rng.choice(spec["peer_pool"]),
                "background": "background",
            }
            order = list(design["required_requests"])
            if rng.random() < design["optional_second_peer_probability"]:
                kinds["peer-b"] = rng.choice(spec["peer_pool"])
                order.append("peer-b")
            rng.shuffle(order)
            arrivals = []
            at = 0.0
            for owner in order:
                arrivals.append(Request(owner, kinds[owner], rng.choice(design["steps"]), at))
                at += rng.choice(design["interarrival_seconds"])
            signature = tuple((r.kind, r.steps, r.arrival_seconds) for r in arrivals)
            if signature not in signatures:
                signatures.add(signature)
                yield f"{condition}-{trace_index:02d}", tuple(arrivals)
                break


def _inventory(condition):
    original = inventory()
    if condition is None:
        return original
    spec = DESIGN["conditions"][condition]
    changed = tuple(
        replace(node, cpu_capacity=certified(Unit.MILLICORES, spec["cpu_millicores"]),
                ram_capacity=certified(Unit.RAM_BYTES, spec["host_ram_gib"] * GIB))
        if node.node_id == TARGET else node for node in original.nodes
    )
    return replace(original, topology_revision=f"h2.3-fixture-{condition}-v1", nodes=changed)


def _foreground_inventory(snapshot):
    """Only b-compact is in scope for foreground workloads; the ledger still sees all nodes."""
    return replace(snapshot, nodes=tuple(node for node in snapshot.nodes if node.node_id == TARGET),
                   links=tuple(link for link in snapshot.links if link.node_ids == (TARGET,)))


def _profiles(request, snapshot):
    foreground = request.kind != "background"
    proposal_inventory = _foreground_inventory(snapshot) if foreground else snapshot
    sku = "A40" if foreground else "A100"
    recipes = tuple(Recipe(name, sku, (1,), cpu, ram, seconds)
                    for name, cpu, ram, seconds in DESIGN["fixtures"][request.kind])
    job, plans, evidence = build_job(request.owner, recipes, proposal_inventory, steps=request.steps)
    return job, plans, evidence, proposal_inventory


def _make_input(name, trace_id, requests, snapshot, forecast):
    jobs, catalogs = {}, {}
    for request in requests:
        job, plans, evidence, proposal_inventory = _profiles(request, snapshot)
        jobs[job.job_id] = job
        catalogs[job.job_id] = plans, evidence, proposal_inventory

    def provider(job):
        plans, evidence, proposal_inventory = catalogs[job.job_id]
        return GENERATOR.generate(job, plans, proposal_inventory, evidence)

    return TraceInput(name, trace_id, snapshot, jobs, requests, provider, forecast)


def _forecast(snapshot):
    # Built from the precommitted design before any actual trace is sampled.
    demands = []
    for entry in DESIGN["design"]["probe_pool"]:
        kind = entry["kind"]
        job, plans, evidence, proposal_inventory = _profiles(Request(kind, kind, 2, 0), snapshot)
        pool = GENERATOR.generate(job, plans, proposal_inventory, evidence)
        demands.append(ForecastDemand(kind, pool.options, entry["weight"]))
    return FragmentationEstimator(demands)


def demonstrations():
    snapshot = _inventory(None)
    forecast = _forecast(snapshot)
    for name, rows in DESIGN["demos"].items():
        yield _make_input(name, name, tuple(Request(*row) for row in rows), snapshot, forecast)


def grouped_inputs():
    for condition in DESIGN["conditions"]:
        snapshot = _inventory(condition)
        forecast = _forecast(snapshot)
        for trace_id, requests in _requests(condition):
            yield _make_input(condition, trace_id, requests, snapshot, forecast)
