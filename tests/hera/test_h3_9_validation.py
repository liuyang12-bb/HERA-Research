"""Exact identity, fixed menu, resource witness and native feedback regression."""
import pytest

from adapters.rubick_fallback import FallbackConfig
from experiments.hera.h3_9.controlled import PartitionedNative, menus
from experiments.hera.h3_9.diagnostics import inspect
from experiments.hera.h3_9.freeze import INPUTS
from experiments.hera.h3_9.reference import materialize
from experiments.hera.h3_9.run import load_case, verify_inputs
from hera_sim.config import read


def test_frozen_inputs_and_case_budget_are_preserved():
    study = read(INPUTS / "manifest.json")
    verify_inputs(study)
    assert len(study["native"]) + len(study["controlled"]) == 24
    assert sum(c == "B1" for c, _ in study["controlled"]) == 0
    assert study["cases"]["D1"]["jobs"] == 48
    assert all(24 <= study["cases"][k]["jobs"] <= 48 for k, _ in study["controlled"])


def test_common_menu_has_two_different_gpu_counts_and_pinned_sku():
    data, workload, _ = load_case("A1")
    routes, views = menus(workload, data)
    assert set(views) == {"a100", "v100"}
    for key, plans in workload.records.items():
        assert {p.plan.gpu.count for p in plans} == {1, 2}
        assert all(p.plan.gpu.skus == {routes[key]} and p.plan.parallelism is None for p in plans)
    for sku, records in views.items():
        assert len({r.arena_key for r in records}) == len(records)
        assert all(r.arena_key[3] == sku for r in records)


@pytest.mark.parametrize("native", ["arena", "rubick"])
def test_native_offer_admission_and_release_share_physical_node_map(native):
    data, workload, snap = load_case("A1")
    instance = PartitionedNative(native, snap, workload, data, FallbackConfig(6, 24, None))
    start = (next(x for x in workload.trace if x.kind.endswith(sku)) for sku in ("a100", "v100"))
    jobs = tuple(start)
    launches, audit = instance.schedule(0, jobs, {j.job.job_id: j for j in jobs}, {})
    assert len(launches) == 2 and set(audit["native_by_sku"]) == {"a100", "v100"}
    authorized = {r.job.job_id: r.kind for r in jobs}
    for launch in launches:
        row = launch.allocation
        sku = row["gpu_sku"]
        allowed = workload.records[authorized[launch.job_id]]
        assert row["plan_id"] in {p.plan.plan_id for p in allowed}
        assert (int(row["nodes"][0][1:]) >= 4) == (sku == "v100")
        if native == "rubick":
            own = audit["native_by_sku"][sku]["next_previous"]["gpu"][launch.job_id]
            assert own == [row["native_node"]] * row["gpu_count"]
    for launch in launches:
        instance.release(launch.job_id)
    assert not instance.ledger.snapshot().usage()


def test_cpu_idle_only_counts_if_a_waiter_fits_gpu_but_all_plans_fail_host():
    _, workload, snap = load_case("A1")
    options, _ = materialize(snap, workload)
    kind = "low-a100"
    wide = next(p for p in options[kind] if p.node == "n0" and p.plan.plan.gpu.count == 2)
    assert wide.gpus == ("n0/g0", "n0/g1")
    rows = [
        {"workload": kind, "arrival_s": 0, "start_s": 0, "finish_s": 10,
         "allocation": {"claims": {str(c.key): c.amount for c in wide.claims}}},
        {"workload": kind, "arrival_s": 0, "start_s": None, "finish_s": None, "allocation": None},
    ]
    r = inspect({"jobs": rows, "termination": "NO_FUTURE_PROGRESS", "simulation_end_s": 10}, snap, options)
    assert r["metrics"]["host_blocked_gpu_slot_seconds"] == 20
    assert r["metrics"]["host_blocked_cpu_only_slot_seconds"] == 20
    assert r["node_events"][0]["nodes"]["n1"]["host_blocked_idle_gpu_slots"] == 0


def test_c_has_cpu_ram_complementarity_on_different_nodes():
    _, work, snap = load_case("C1")
    _, table = materialize(snap, work)
    rows = {(row["workload"], row["plan"], row["node"]): row["status"] for row in table}
    assert rows["low-v100", "wide-2gpu", "n0"] == "PASS"
    assert rows["low-v100", "wide-2gpu", "n1"] == "FAIL"
    assert rows["middle-v100", "wide-2gpu", "n0"] == "FAIL"
    assert rows["middle-v100", "wide-2gpu", "n1"] == "PASS"
