"""Standalone event semantics and queue-aware hard-gate regression."""
from dataclasses import replace
from pathlib import Path

import pytest

from hera.search.budget import SearchBudgetManager
from hera.search.queue_aware import Interval, earliest_fit
from hera.resources import ResourceClaim, ResourceKey, ResourceKind
from hera_sim.config import SimulationConfig, read
from hera_sim.events import EventEngine, Kind
from hera_sim.inputs import parse_cluster, parse_workload
from hera_sim.scheduler_adapter import HeraSchedulerAdapter
from hera_sim.simulator import Simulator


EXAMPLES = Path("experiments/hera/h3_8/examples")
CLASS = "SYNTHETIC_FIXTURE"


def cluster(slots=1, cpu=4000, ram=4000, pool=False):
    return {"resource_class": CLASS, "schema_version": 1, "nodes": [
        {"id": "n0", "cpu_m": cpu, "ram_bytes": ram, "numa": [],
         "gpus": [{"id": f"g{i}", "sku": "test-SKU", "vram_bytes": 8192} for i in range(slots)],
         **({"parent_cpu_budget": {"id": "pool-n0", "capacity_basis_points": 10000}} if pool else {})}
    ]}


def variant(name="normal", sku="test-SKU", timing=1., cpu=1000, ram=1000, parent=None):
    return {"name": name, "backend": "synthetic", "backend_version": "v1", "microbatch": 4,
            "accumulation": 2, "parallelism": {"dp": 1, "pp": 1, "tp": 1},
            "groups": [{"role": "node", "sku": sku, "count": 1, "cpu_m": cpu, "ram_bytes": ram,
                        "vram_bytes": 512}],
            "timing": {"evidence": "SYNTHETIC_PROFILE", "seconds_per_step": timing},
            **({"parent_cpu_budget_basis_points": parent} if parent is not None else {})}


def trace(arrivals, plans=None, steps=2):
    return {"resource_class": CLASS, "schema_version": 1, "workload_types": {
        "tiny": {"model": "test", "identity": "optimizer-step protocol", "dtype": "fp32", "optimizer": "SGD",
                 "training_semantics": "fixture", "global_batch": 8, "plans": plans or [variant()]}},
        "jobs": [{"id": f"j{i:02}", "workload": "tiny", "arrival_s": t, "steps": steps} for i, t in enumerate(arrivals)]}


def simulate(work, hardware, **kwargs):
    w, s = parse_workload(work), parse_cluster(hardware)
    cfg = SimulationConfig(budget_mode="deterministic_replay", diagnostics="full", **kwargs)
    adapter = HeraSchedulerAdapter(s, w.catalog(), cfg)
    return Simulator(s, w.trace, adapter, cfg).run()


@pytest.mark.parametrize("arrivals,slots,starts,finishes", [
    ([0], 1, [0], [2]),
    ([0, 0], 2, [0, 0], [2, 2]),
    ([0, 0, 0], 1, [0, 2, 4], [2, 4, 6]),
    ([0, 1, 3], 1, [0, 2, 4], [2, 4, 6]),
])
def test_arrival_execution_completion_and_release(arrivals, slots, starts, finishes):
    outcome = simulate(trace(arrivals), cluster(slots))
    assert [j["start_s"] for j in outcome["jobs"]] == starts
    assert [j["finish_s"] for j in outcome["jobs"]] == finishes
    assert outcome["metrics"]["completed_jobs"] == len(arrivals)
    assert all(j["jct_s"] == j["wait_s"] + j["execution_s"] for j in outcome["jobs"])
    assert outcome["termination"] == "COMPLETE" and not outcome["claims_at_end"]
    assert outcome["reservation_events"][-1]["GPU_SLOT"] == 0


def test_same_timestamp_priorities_coalesce_release_arrival_and_start():
    outcome = simulate(trace([0, 2]), cluster())
    events = [e["event"] for e in outcome["events"] if e["at_s"] == 2]
    assert events == ["JOB_COMPLETION", "RESOURCE_RELEASE", "JOB_ARRIVAL", "SCHEDULING_TRIGGER", "JOB_START"]
    assert len([r for r in outcome["rounds"] if r["at_s"] == 2]) == 1


def test_event_fifo_for_ties_and_no_backdating():
    engine = EventEngine()
    engine.push(2, Kind.JOB_ARRIVAL, "a")
    engine.push(2, Kind.JOB_ARRIVAL, "b")
    engine.push(2, Kind.JOB_COMPLETION, "prior")
    assert [engine.pop().payload for _ in range(3)] == ["prior", "a", "b"]
    with pytest.raises(ValueError, match="reverse"):
        engine.push(2, Kind.JOB_COMPLETION, "too late")


@pytest.mark.parametrize("kind", ["CPU", "HOST_RAM"])
def test_host_domains_block_even_when_gpu_slots_are_idle(kind):
    available = {"cpu": 1000} if kind == "CPU" else {"ram": 1000}
    result = simulate(trace([0, 0]), cluster(2, **available))
    assert [j["start_s"] for j in result["jobs"]] == [0, 2]
    assert result["metrics"]["gpu_reservation_utilization"] == 0.5
    assert result["reservation_integrals"][kind] == 4000


def test_unknown_capacity_or_shape_keeps_unfinished_jobs_in_cohort():
    result = simulate(trace([0], [variant(cpu=None)]), cluster())
    assert result["termination"] == "NO_FUTURE_PROGRESS"
    assert result["jobs"][0]["status"] == "WAITING"
    assert result["metrics"]["mean_jct_s"] is None and not result["claims_at_end"]
    profile = variant(sku="different")
    mismatch = simulate(trace([0], [profile]), cluster())
    assert mismatch["metrics"]["completed_jobs"] == 0


def test_horizon_keeps_running_and_not_yet_arrived():
    result = simulate(trace([0, 8]), cluster(), horizon_s=1)
    assert [j["status"] for j in result["jobs"]] == ["RUNNING", "FUTURE"]
    assert result["metrics"]["completed_jobs"] == 0 and result["metrics"]["mean_jct_s"] is None
    assert result["reservation_integrals"]["GPU_SLOT"] == 1
    assert result["claims_at_end"]["GPU_SLOT/n0/g0"] == 1


def test_heterogeneous_inventory_and_two_node_plan_use_exact_claims():
    result = simulate(read(EXAMPLES / "workload.json"), read(EXAMPLES / "cluster.json"))
    gang, single, _ = result["jobs"]
    alloc = gang["allocation"]
    assert alloc["gpu_sku"] == "example-A" and alloc["gpu_count"] == 2 and len(alloc["nodes"]) == 2
    assert alloc["claims"]["BANDWIDTH/network"] == 4_000_000_000
    assert alloc["claims"]["CPU/n0/local"] == 2000
    assert any(key.startswith("BANDWIDTH/p") for key in alloc["claims"])
    assert single["allocation"]["gpu_sku"] == "example-B"
    assert result["termination"] == "COMPLETE"


def test_timing_bound_to_correct_gpu_shape():
    raw = variant()
    raw["timing"] = {"evidence": "MEASURED_TRAINING_SOLO", "seconds_per_step": 1.,
                     "sku": "test-SKU", "gpu_count": 2, "global_batch": 8, "source_binding": "p"}
    raw["source_binding"] = "p"
    with pytest.raises(ValueError, match="timing evidence"):
        parse_workload(trace([0], [raw]))


def test_joint_can_accept_two_lean_and_does_not_see_future_arrivals():
    plans = [variant(parent=10000), variant("cpu-lean", timing=1.25, parent=5000)]
    a = simulate(trace([0, 0], plans), cluster(2, pool=True), policy="queue-aware")
    b = simulate(trace([0, 0, 3], plans), cluster(2, pool=True), policy="queue-aware")
    assert [j["allocation"]["plan"] for j in a["jobs"]] == ["cpu-lean", "cpu-lean"]
    assert [j["start_s"] for j in a["jobs"]] == [0, 0]
    assert a["rounds"][0]["committed"] == b["rounds"][0]["committed"]
    assert a["rounds"][0]["joint"]["predicted_sum_completion_s"] == b["rounds"][0]["joint"]["predicted_sum_completion_s"]
    assert a["claims_at_end"] == {}


def test_budget_fallback_uses_only_safe_original_policy_candidate():
    plans = [variant(parent=10000), variant("cpu-lean", timing=1.25, parent=5000)]
    result = simulate(trace([0, 0], plans), cluster(2, pool=True), policy="queue-aware", joint={"combinations": 1})
    audit = result["rounds"][0]["joint"]
    assert (audit["status"], audit["reason"], audit["combinations"]) == ("FALLBACK", "COMBINATION_LIMIT", 1)
    assert result["rounds"][0]["committed"] == ["j00"]
    assert result["jobs"][0]["allocation"]["plan"] == "normal"
    assert result["metrics"]["budget_exhaustion_rounds"] >= 1 and not result["claims_at_end"]


def test_rolling_slice_visits_later_jobs_after_an_exhausted_prefix():
    result = simulate(trace([0] * 36, steps=1), cluster(2), policy="queue-aware",
                      search={"max_candidates_per_job": 1}, retry_s=.01, max_idle_retries=3)
    seen = {row["job"] for r in result["rounds"] for row in r["decisions"]}
    assert result["rounds"][0]["rolling_progress"]
    assert result["rounds"][0]["joint"]["waiting"] == 32
    assert "j35" in seen and result["metrics"]["completed_jobs"] == 36


def test_continuous_claim_check_respects_future_bookings_and_release_boundary():
    key = ResourceKey(ResourceKind.HOST_RAM, "n0")
    claim = ResourceClaim(key, 5)
    budget = SearchBudgetManager(SimulationConfig(budget_mode="deterministic_replay").settings()).start_job()
    assert earliest_fit((claim,), 3., {key: 8}, {}, (Interval(2., 4., (claim,)),), budget) == 4.
    assert earliest_fit((claim,), 2., {key: 8}, {}, (Interval(2., 4., (claim,)),), budget) == 0.


def test_deterministic_runs_choose_equal_plans_placements_and_events():
    inputs = trace([0, 0, 1, 5], [variant(parent=10000), variant("cpu-lean", timing=1.2, parent=5000)])
    first = simulate(inputs, cluster(2, pool=True), policy="queue-aware")
    second = simulate(inputs, cluster(2, pool=True), policy="queue-aware")
    for key in ("jobs", "events", "reservation_events", "claims_at_end"):
        assert first[key] == second[key]
    assert [r["joint"] for r in first["rounds"]] == [r["joint"] for r in second["rounds"]]


def test_standalone_defaults_preserve_history_without_importing_its_entrypoints():
    from dataclasses import asdict
    from hera_sim.config import DEFAULT_SEARCH
    common = read("experiments/hera/h2_8/search_config.json")
    assert read(DEFAULT_SEARCH) == common
    assert asdict(SimulationConfig().settings()) == common
    assert SimulationConfig().policy == "no-fragmentation"
    assert replace(SimulationConfig(), policy="completion-no-fragmentation").settings().per_job_search_budget_ms == 5


def test_rolling_retry_budget_terminates_when_no_head_has_certified_resources():
    result = simulate(trace([0] * 35, [variant(cpu=None)]), cluster(), policy="queue-aware",
                      search={"max_candidates_per_job": 1}, retry_s=.01, max_idle_retries=2)
    assert result["termination"] == "NO_FUTURE_PROGRESS" and not result["claims_at_end"]
    assert result["simulation_end_s"] < .2
    assert any(r["decisions"][0]["job"] == "j32" for r in result["rounds"])


def test_submitted_and_remaining_steps_are_distinct_after_completion():
    result = simulate(trace([0, 2, 10], steps=2), cluster(), horizon_s=3.1)
    finished, active, future = result["jobs"]
    assert [j["global_batch"] for j in result["jobs"]] == [8, 8, 8]
    assert [j["submitted_optimizer_steps"] for j in result["jobs"]] == [2, 2, 2]
    assert [j["remaining_optimizer_steps"] for j in (finished, active, future)] == [0, 1, 2]
