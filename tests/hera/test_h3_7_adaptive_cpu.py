"""Measured projections, real scoring behavior and shared admission in H3.7."""
from dataclasses import replace

import pytest

from adapters.budget import search_settings
from experiments.hera.h2_9_2.resource_replay import RubickEpisode, instance_on
from experiments.hera.h3_7.profiles import FROZEN, audit_profiles, candidate_records, inventory, read, static_view
from experiments.hera.h3_7.run import input_rows
from hera.catalog import CandidateCatalog, certified
from hera.index import NodeResourceIndex
from hera.ledger.indexed import IndexedResourceLedger
from hera.models import Job, Unit
from hera.resources import check_candidate_feasibility
from hera.search import AnytimeSearch
from hera.search.budget import SearchBudgetManager


@pytest.fixture(scope="module")
def case():
    cfg = read(FROZEN)
    measured = audit_profiles(cfg)
    records, work = candidate_records(cfg, measured)
    return cfg, measured, records, work


def test_solo_evidence_stays_bound_to_exact_workload_and_contract(case):
    cfg, measured, records, work = case
    assert len({label.key for label in work.values()}) == 3
    assert measured["low"]["paired_distribution"]["n"] == 3
    assert all(measured[k]["paired_distribution"]["n"] == 5 for k in ("middle", "high"))
    for label, row in measured.items():
        n, l = (row["plans"][name] for name in ("normal", "cpu-lean"))
        assert n["binding"]["workload_id"] == l["binding"]["workload_id"]
        assert n["binding"]["plan_id"] != l["binding"]["plan_id"]
        assert row["alpha_cpu"] == pytest.approx(l["step_time"]["median"] / n["step_time"]["median"])
        assert row["physical_pair_slowdown"] is None and row["strict_deployment_resource_bounds"] is None
        projected = records[label]["cpu-lean"]
        assert projected.fields["native_cpu"].kind == "SOURCE_MEASURED"
        assert projected.fields["parent_reservation"].kind == "SYNTHETIC_ASSUMPTION"
        assert projected.template.parent_cpu_budget.value == 5000
    a, b = (static_view(records, name) for name in ("normal", "cpu-lean"))
    for label, plans in records.items():
        assert a.arena_lookup(plans["normal"].arena_key).plan_id != b.arena_lookup(plans["cpu-lean"].arena_key).plan_id
        assert a.rubick_offers()[label][1][1]["id"] == plans["normal"].plan_id


def test_frozen_topology_control_has_same_jobs_and_total_devices(case):
    cfg, measured, records, work = case
    traces = {name: input_rows(scene, cfg) for name, scene in cfg["scenes"].items()}
    assert traces["A-roomy"] == traces["B-tight"]
    assert [row["at_s"] for row in traces["C-staggered"]] == [0] * 8 + [5] * 8 + [12] * 8
    for scene, rows in traces.items():
        assert len(rows) == 24 and len({r["job_id"] for r in rows}) == 24
        assert {r["training_samples"] for r in rows} == {960}
        snap = inventory(cfg, scene, measured["low"]["plans"]["normal"]["device"])
        assert sum(len(n.gpus) for n in snap.nodes) == 8


def scheduler_for(case, scene):
    cfg, measured, records, work = case
    snap = inventory(cfg, scene, measured["low"]["plans"]["normal"]["device"])
    catalog = CandidateCatalog(r.template for rows in records.values() for r in rows.values())
    settings = replace(search_settings("deterministic_replay"), fragmentation_cost=0.)
    ledger = IndexedResourceLedger(snap)
    with ledger.read() as state:
        index = NodeResourceIndex(state, (r.template for plans in records.values() for r in plans.values()))
        search = AnytimeSearch(catalog, index, None, settings)
    return snap, ledger, search


def decision(search, work, label):
    candidate = search.search(Job(f"test-{label}", work[label], 30, work[label].source),
                              SearchBudgetManager(search.config))
    return candidate.selected.template.plan.strategy if candidate.selected else None


def test_sensitive_choices_respond_to_available_budget(case):
    cfg, measured, records, work = case
    _, _, ample = scheduler_for(case, "A-roomy")
    snap, ledger, tight = scheduler_for(case, "B-tight")
    assert decision(ample, work, "low") == "normal"
    assert decision(tight, work, "low") == "cpu-lean"
    assert decision(tight, work, "high") == "normal"
    assert decision(tight, work, "middle") == "normal"
    with ledger.read() as state:
        for i, node in enumerate(snap.nodes):
            plan = records["low"]["cpu-lean" if i == 0 else "normal"].template
            hold = Job(f"hold{i}", work["low"], 30, work["low"].source)
            item = instance_on(state, plan, hold, node)
            ledger.reserve_and_commit(item.allocation, state.generation)
        assert decision(tight, work, "middle") == "cpu-lean"
        ledger.release("hold1")
        assert decision(tight, work, "middle") == "normal"


def test_ram_stays_a_hard_gate_for_both_cpu_plans(case):
    cfg, measured, records, work = case
    snap, _, _ = scheduler_for(case, "B-tight")
    n0 = snap.nodes[0]
    cramped = replace(n0, ram_capacity=certified(512 << 20, Unit.RAM_BYTES, n0.source))
    snap = replace(snap, nodes=(cramped,))
    ledger = IndexedResourceLedger(snap)
    job = Job("host-short", work["low"], 30, work["low"].source)
    with ledger.read() as state:
        for offer in records["low"].values():
            item = instance_on(state, offer.template, job, cramped)
            check = check_candidate_feasibility(item.allocation, snap)
            assert check.status == "FAIL" and any(c.subject == "HOST_RAM/n0" and c.status == "FAIL" for c in check.checks)
    assert not ledger.snapshot().usage()


def test_rubick_static_workload_keys_keep_real_model_and_accept_eighth_node(case, monkeypatch):
    from experiments.hera.h2_9_2.resource_fixture import Submission
    cfg, measured, records, work = case
    view = static_view(records, "normal")
    snap = inventory(cfg, "A-roomy", measured["low"]["plans"]["normal"]["device"])
    spec = {"rubick_cpu_m_per_accounting_unit": 500, "rubick_host_gib_per_accounting_unit": 1}
    engine = RubickEpisode(snap, {key: r.template for key, r in view.provider.records.items()}, spec,
                           profile_view=view, single_gpu_view=True,
                           native_model_names={label: w.model_revision for label, w in work.items()})
    jobs = {label: Submission(0, label, Job(label, work[label], 30, work[label].source))
            for label in ("low", "middle")}
    offered = {label: (records[label]["normal"].plan_id,) for label in jobs}
    def propose(info, nodes, previous):
        low, middle = info["low"], info["middle"]
        assert low.model_name == middle.model_name == "resnet18_cifar"
        assert low.res_matrix[1][1][0][0] != middle.res_matrix[1][1][0][0]
        return {"gpu": {"low": [7], "middle": [6]}, "exec_plan": offered}, {"input_jobs": {k: {} for k in jobs}}
    monkeypatch.setattr(engine.official, "optimize", propose)
    starts, round_ = engine.admit(0, jobs.values(), jobs, {})
    assert round_["next_previous"]["exec_plan"] == offered
    assert [row["node"] for _, row in starts] == ["n7", "n6"]
    for job, _ in starts:
        engine.release(job.job_id)
    assert not engine.ledger.snapshot().usage()
