"""Contracts, transaction boundaries, and adapters for H3.6."""
from dataclasses import replace

import pytest

from adapters.budget import search_settings
from adapters.rubick import projected_matrix
from experiments.hera.h2_9_2.resource_replay import RubickEpisode, instance_on
from experiments.hera.h3_5.environment import FROZEN as TRAINING_CONFIG
from experiments.hera.h3_6.pair import comparable_pair, coverage, group_plan
from experiments.hera.h3_6.profiles import FROZEN, UNIT, inventory, load_measurements, profiles, read, trace, view
from hera.catalog import CandidateCatalog, certified
from hera.index import NodeResourceIndex
from hera.ledger import AdmissionRejected, NodeResourceLedger
from hera.ledger.indexed import IndexedResourceLedger, ResourceStateSummary
from hera.models import ResourceEvidence, Unit
from hera.resources import ParentCPUBudget, ResourceKey, ResourceKind, check_candidate_feasibility
from hera.search import AnytimeSearch, FeasibilityCache
from hera.search.budget import SearchBudgetManager


@pytest.fixture(scope="module")
def scenario():
    frozen = read(FROZEN)
    measured, _, sha = load_measurements(frozen)
    plans, work = profiles(frozen, measured, sha, 1.)
    snapshot = inventory(frozen, measured["normal"]["device"]["sku"], 2)
    templates = {k: row.template for k, row in plans.items()}
    return frozen, plans, snapshot, templates, trace(frozen, work)


def test_wrong_unit_unknown_demand_and_wrong_parent_are_distinct(scenario):
    _, _, snapshot, templates, jobs = scenario
    state = ResourceStateSummary(snapshot)
    node = snapshot.nodes[0]
    candidate = instance_on(state, templates["normal"], jobs[0].job, node).allocation
    req = candidate.requirements.parent_cpu_budget
    source = req.reserved.source
    with pytest.raises(ValueError, match="basis-point unit"):
        ParentCPUBudget(req.domain_id, certified(10000, Unit.MILLICORES, source))
    for budget, status, code in (
        (replace(req, reserved=certified(10000, Unit.MILLICORES, source)), "FAIL", "PARENT_CPU_BUDGET_UNIT"),
        (replace(req, domain_id=snapshot.nodes[1].parent_cpu_budget.domain_id), "FAIL", "PARENT_CPU_BUDGET_DOMAIN"),
        (replace(req, node_id="n1"), "FAIL", "PARENT_CPU_BUDGET_DOMAIN"),
        (replace(req, reserved=ResourceEvidence.unknown(UNIT, source, "absent")), "UNKNOWN",
         "PARENT_CPU_BUDGET_DEMAND_UNCERTIFIED"),
        (None, "UNKNOWN", "PARENT_CPU_BUDGET_DEMAND_MISSING"),
    ):
        report = check_candidate_feasibility(replace(candidate, requirements=replace(
            candidate.requirements, parent_cpu_budget=budget)), snapshot)
        assert report.status == status and any(check.code == code for check in report.checks)
    unknown = replace(node.parent_cpu_budget, capacity=ResourceEvidence.unknown(UNIT, source, "capacity absent"))
    unknown_snapshot = replace(snapshot, nodes=(replace(node, parent_cpu_budget=unknown), *snapshot.nodes[1:]))
    assert check_candidate_feasibility(candidate, unknown_snapshot).status == "UNKNOWN"
    with pytest.raises(ValueError, match="exactly one node"):
        replace(snapshot, nodes=(node, replace(snapshot.nodes[1], parent_cpu_budget=node.parent_cpu_budget)))


@pytest.mark.parametrize("ledger_class", [NodeResourceLedger, IndexedResourceLedger])
def test_atomic_pool_and_gpu_release(ledger_class, scenario):
    _, _, snapshot, templates, jobs = scenario
    ledger = ledger_class(snapshot)
    node, sibling, *_ = snapshot.nodes
    key = ResourceKey(ResourceKind.PARENT_CPU_BUDGET, node.node_id, node.parent_cpu_budget.domain_id)

    def reserve(plan, entry, node):
        state = ResourceStateSummary(ledger.snapshot())
        instance = instance_on(state, templates[plan], entry.job, node)
        return ledger.reserve(instance.allocation, state.generation)

    first = reserve("cpu-lean", jobs[0], node)
    ledger.commit(first.lease_id)
    before = ledger.snapshot()
    with pytest.raises(AdmissionRejected) as error:
        reserve("normal", jobs[1], node)
    assert ledger.snapshot() == before
    assert any(c.subject == str(key) and c.available == 5000 and c.requested == 10000
               for c in error.value.report.checks)
    assert before.gpu_owner(node.gpus[1].gpu_id) is None
    second = reserve("cpu-lean", jobs[1], node)
    assert ledger.snapshot().usage()[key] == 10000
    assert len([c for c in second.claims if c.key == key]) == 1
    third = reserve("normal", jobs[2], sibling)
    ledger.rollback(second.lease_id)  # Cancel before startup.
    ledger.rollback(third.lease_id)
    assert ledger.snapshot().usage()[key] == 5000
    ledger.release(first.owner_id)  # Common committed-owner cleanup.
    ledger.validate()
    assert not ledger.snapshot().usage()


def test_failure_during_commit_rolls_back_all_claims(scenario, monkeypatch):
    _, _, snapshot, templates, jobs = scenario
    ledger = IndexedResourceLedger(snapshot)
    with ledger.read() as state:
        candidate = instance_on(state, templates["normal"], jobs[0].job, snapshot.nodes[0])
    def fail(_):
        raise RuntimeError("injected commit failure")
    monkeypatch.setattr(ledger, "commit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        ledger.reserve_and_commit(candidate.allocation, candidate.generation)
    assert not ledger.snapshot().usage()
    assert ledger.audit_log()[-1].action == "ROLLBACK"
    with ledger.read() as state:
        updated = instance_on(state, templates["normal"], jobs[1].job, snapshot.nodes[0])
    monkeypatch.undo()
    lease = ledger.reserve_and_commit(updated.allocation, updated.generation)
    ledger.release(lease.owner_id)  # Same release path on a completed or failed worker.
    ledger.validate()
    assert not ledger.snapshot().usage()


def test_index_and_feasibility_cache_invalidate_on_quota_updates(scenario):
    _, _, snapshot, templates, jobs = scenario
    ledger = IndexedResourceLedger(snapshot)
    normal, lean = (templates[key] for key in ("normal", "cpu-lean"))
    node = snapshot.nodes[0]
    with ledger.read() as state:
        index = NodeResourceIndex(state, (normal, lean))
        cache = FeasibilityCache(8)
        first = instance_on(state, lean, jobs[0].job, node)
        lease = ledger.reserve_and_commit(first.allocation, first.generation)
        second = instance_on(state, normal, jobs[1].job, node)
        assert index.query_candidate_nodes(normal, state).infeasible_mask & 1
        assert index.query_candidate_nodes(lean, state).possible_mask & 1
        assert cache.evaluate(second, state).status == "FAIL"
        assert cache.evaluate(second, state).status == "FAIL" and cache.hits == 1
        ledger.release(lease.owner_id)
        assert index.query_candidate_nodes(normal, state).possible_mask & 1
        assert cache.evaluate(second, state).status == "PASS"
        modified = replace(normal, parent_cpu_budget=lean.parent_cpu_budget)
        assert modified.fingerprint != normal.fingerprint
        assert modified.vector()[-1] == 5000


def test_bounded_quota_search_retains_only_checked_safe_choice(scenario, monkeypatch):
    _, _, snapshot, templates, jobs = scenario
    state = ResourceStateSummary(snapshot)
    settings = search_settings("bounded")
    assert (settings.per_job_search_budget_ms, settings.scheduling_round_budget_ms) == (5, 100)
    search = AnytimeSearch(CandidateCatalog(templates.values()), NodeResourceIndex(state, templates.values()),
                          None, replace(settings, fragmentation_cost=0.))
    checks = []
    original = search.cache.evaluate
    def check(*args):
        checked = original(*args)
        checks.append(checked.status)
        return checked
    monkeypatch.setattr(search.cache, "evaluate", check)
    budget = SearchBudgetManager(search.config, clock=lambda: 5_100_000 if checks else 0)
    result = search.search(jobs[0].job, budget)
    assert checks == ["PASS"] and result.selected is not None and not result.complete
    assert "JOB_TIME" in result.audit["limits"]
    assert not state.usage()


def test_static_views_identity_provenance_and_solver_plateau(scenario):
    _, records, _, templates, jobs = scenario
    a, b = (records[k] for k in ("normal", "cpu-lean"))
    assert a.plan_id != b.plan_id and a.arena_key == b.arena_key
    assert view(a).arena_lookup(a.arena_key).plan_id == a.plan_id
    assert view(b).arena_lookup(b.arena_key).plan_id == b.plan_id
    assert {t.plan.plan_id for t in CandidateCatalog(templates.values()).for_job(jobs[0].job)} == {a.plan_id, b.plan_id}
    assert a.fields["windows_child_cap"].kind == "SOURCE_MEASURED"
    assert a.fields["parent_cpu_budget"].kind == "SYNTHETIC_ASSUMPTION"
    assert a.fields["certified_deployment_bounds"].raw_value is None
    batch, offers = view(b).rubick_offers()[b.model_key]
    matrix = projected_matrix(offers, batch, single_gpu_view=True)
    assert set(offers) == {1} and matrix[8][1][0][2]["gpu"] == 1
    assert matrix[8][1][0][1] == (b.plan_id,)
    with pytest.raises(ValueError):
        projected_matrix(offers, batch)


def test_rubick_feedback_omits_rejected_and_unsupported_offers(scenario, monkeypatch):
    frozen, records, snapshot, templates, jobs = scenario
    plan = records["normal"]
    engine = RubickEpisode(snapshot, {plan.plan_id: templates["normal"]}, frozen,
                           profile_view=view(plan), single_gpu_view=True)
    entries = jobs[:3]
    accepted, rejected, unsupported = [entry.job.job_id for entry in entries]
    proposal = {"gpu": {accepted: [0], rejected: [0], unsupported: [1, 1]},
                "exec_plan": {entry.job.job_id: (plan.plan_id,) for entry in entries}}
    call = {"input_jobs": {entry.job.job_id: {} for entry in entries}}
    monkeypatch.setattr(engine.official, "optimize", lambda *args: (proposal, call))
    starts, row = engine.admit(0, entries, {entry.job.job_id: entry for entry in entries}, {})
    assert row["status_after_admission"] == {accepted: "RUNNING", rejected: "PENDING", unsupported: "PENDING"}
    assert row["next_previous"]["gpu"] == {accepted: [0]}
    assert row["next_previous"]["cpu"] == {accepted: [0] * 4}
    assert [d["status"] for d in row["decisions"]] == [
        "STARTED", "REJECTED_HARD_GATE", "REJECTED_OUTSIDE_SINGLE_GPU_VIEW"]
    assert starts[0][1]["plan_id"] == plan.plan_id
    engine.release(accepted)
    assert not engine.ledger.snapshot().usage()


def test_pair_matrix_requires_distinct_comparable_devices_and_coverage():
    design = read(TRAINING_CONFIG)
    rule = read(FROZEN)["pair_coverage"]
    a = {"uuid": "physical-test-a", "pci_bus_id": "a", "driver": "test-driver", "sku": "fixture",
         "vram_capacity_bytes": 6 << 30, "vram_free_bytes_before_context": 5 << 30}
    b = dict(a, uuid="physical-test-b", pci_bus_id="b")
    assert comparable_pair((a, dict(b, pci_bus_id="a")), 1536) == ()
    assert comparable_pair((a, dict(b, sku="other")), 1536) == ()
    assert comparable_pair((a, dict(b, vram_free_bytes_before_context=0)), 1536) == ()
    assert group_plan(design, comparable_pair((a,), 1536), 3) == []
    groups = group_plan(design, comparable_pair((a, b), 1536), rule["repeats"])
    pairs = [g for g in groups if g["scope"] == "DUAL_DISTINCT_GPU"]
    assert len(groups) == 18 and len(pairs) == 6
    assert {g["condition"] for g in pairs} == {"normal-pair", "cpu-lean-pair"}
    assert all({w["device"]["uuid"] for w in g["workers"]} == {a["uuid"], b["uuid"]} for g in pairs)
    def interval(start, end):
        return {"phases": {f"steady_{phase}": {"monotonic_ns": int(t * 1e9)}
                           for phase, t in (("start", start), ("end", end))}}
    assert coverage([interval(0, 10), interval(.5, 9)], rule)["coverage_pass"]
    assert not coverage([interval(0, 4), interval(2, 6)], rule)["coverage_pass"]
