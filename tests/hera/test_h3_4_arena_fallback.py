"""Use pinned Arena proposals with the shared gate and bounded node retry."""
from dataclasses import replace
import json

import pytest

from adapters.arena_admission import ArenaAdmissionEpisode, FALLBACK_LABEL, LABEL
from adapters.rubick_fallback import FallbackConfig
from experiments.hera.h2_9_2.resource_replay import run_prepared
from experiments.hera.h3_1.profiles import MANIFEST, ROOT, import_profiles, inventory_and_trace
from experiments.hera.h3_1.run import views


def prepare(monkeypatch, cpu, ram, fallback, *, count=1, clock=None):
    config = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    provider, works = import_profiles(config)
    view = views(provider)["common"]
    inventory, entries = inventory_and_trace(config, works, "roomy")
    nodes = []
    for node, cpu_m, ram_gib in zip(inventory.nodes, cpu, ram, strict=True):
        ram_bytes = ram_gib * 2**30
        nodes.append(replace(node, cpu_capacity=replace(node.cpu_capacity,
                             value=cpu_m, certified_upper=cpu_m, certified_lower=cpu_m),
                             ram_capacity=replace(node.ram_capacity, value=ram_bytes,
                                                  certified_upper=ram_bytes, certified_lower=ram_bytes)))
    inventory = replace(inventory, nodes=tuple(nodes))
    entry = entries[0]
    jobs = [replace(entry, job=replace(entry.job, job_id=f"j{i}")) for i in range(count)]
    extras = {"fallback_clock": clock} if clock else {}
    episode = ArenaAdmissionEpisode(inventory, view, fallback_config=fallback, **extras)

    def pin(at, entry, record, table):
        # Isolate which node an otherwise valid native one-card offer targets.
        fit = record.template.plan.gpu.count == 1
        return {"plan_id": record.plan_id, "native_fit": fit, "native_gain_samples_per_s": 1.0 if fit else None,
                "proposed_gpu_ids_by_node": {"n0": ["n0/g0"]} if fit else {}, "unsupported_changes": []}

    monkeypatch.setattr(episode, "_native_proposal", pin)
    return config["execution"], episode, inventory, view, jobs


def replay(spec, engine, inventory, view, jobs):
    return run_prepared(spec, "arena-boundary", "arena", lambda: (inventory, view.catalog(), jobs, engine))


@pytest.mark.parametrize("cpu, ram, rejected", [((2000, 9000, 9000, 9000), (32,)*4, "CPU/"),
                                                ((9000,)*4, (8, 32, 32, 32), "HOST_RAM/")])
def test_native_host_rejection_accepts_same_plan_elsewhere_and_releases(monkeypatch, cpu, ram, rejected):
    spec, arena, inventory, view, jobs = prepare(monkeypatch, cpu, ram, FallbackConfig(6, 24, None))
    result = replay(spec, arena, inventory, view, jobs)
    first = result["rounds"][0]
    decision, = first["decisions"]
    native, = decision["admission_attempts"]
    alternate, = first["fallback"]["attempts"]
    assert result["policy"] == FALLBACK_LABEL
    assert native["status"] == "REJECTED_HARD_GATE"
    assert any(r["subject"].startswith(rejected) for r in native["checks"])
    assert alternate["plan_id"] == native["plan_id"]
    assert (alternate["node"], alternate["status"], decision["status"]) == ("n1", "STARTED", "STARTED")
    assert result["jobs"][0]["start_s"] == 0
    assert result["termination"] == "COMPLETE" and not result["claims_at_end"] and not result["active_leases_at_end"]


def test_static_infeasibility_stays_pending_and_legacy_mode_stays_native(monkeypatch):
    spec, arena, inventory, view, jobs = prepare(monkeypatch, (2000,)*4, (32,)*4, FallbackConfig(6, 24, None))
    result = replay(spec, arena, inventory, view, jobs)
    assert result["termination"] == "INCOMPLETE" and result["metrics"]["mean_jct"]["value"] is None
    assert result["waiting_at_end"] == ["j0"] and not result["claims_at_end"]
    assert len(result["rounds"][0]["fallback"]["attempts"]) == 3
    assert not result["rounds"][0]["fallback"]["retry_needed"] and not result["retry_events_s"]

    spec, legacy, inventory, view, jobs = prepare(monkeypatch, (2000, 9000, 9000, 9000), (32,)*4, None)
    case = replay(spec, legacy, inventory, view, jobs)
    assert case["policy"] == LABEL and "fallback" not in case["rounds"][0]
    assert case["waiting_at_end"] == ["j0"]


def test_round_budget_uses_positive_retry_without_repeating_checked_candidate(monkeypatch):
    spec, arena, inventory, view, jobs = prepare(monkeypatch, (2000, 2000, 9000, 9000), (32,)*4,
                                                 FallbackConfig(6, 1, None))
    result = replay(spec, arena, inventory, view, jobs)
    first, resumed = (row["fallback"] for row in result["rounds"][:2])
    assert first["round_exhaustion"] == "ROUND_CHECKS" and first["retry_needed"]
    assert first["attempts"][0]["node"] == "n1" and not first["successes"]
    assert resumed["attempts"][0]["node"] == "n2" and resumed["seen_skips"] == 1
    assert result["retry_events_s"] == [spec["retry_delay_s"]]
    assert result["jobs"][0]["start_s"] == spec["retry_delay_s"]
    assert result["termination"] == "COMPLETE" and not result["claims_at_end"]


@pytest.mark.parametrize("ticks, visits, skips", [([0, 2_000_000], 0, 0), ([0, 0, 0, 2_000_000], 2, 1)])
def test_seen_candidates_also_check_time(monkeypatch, ticks, visits, skips):
    clock = iter(ticks)
    _, arena, _, view, jobs = prepare(monkeypatch, (2000,)*4, (32,)*4, FallbackConfig(6, 24, 1),
                                      clock=lambda: next(clock))
    entry, = jobs
    single = next(view.execution(key) for key in view.allowed_execution_plan_ids
                  if view.execution(key).template.plan.workload == entry.job.workload
                  and view.execution(key).template.plan.gpu.count == 1)
    arena._failed_fallbacks[entry.job.job_id] = {(single.plan_id, f"n{i}", (f"n{i}/g0",)) for i in (1, 2, 3)}
    starts, row = arena.admit(0, jobs, {entry.job.job_id: entry}, {})
    counts = row["fallback"]
    assert not starts and counts["checks"] == 0
    assert counts["round_exhaustion"] == "ROUND_TIME" and arena.retry_needed
    assert (counts["visited_candidates"], counts["seen_skips"]) == (visits, skips)
    assert not arena.ledger.snapshot().usage()


def test_real_release_allows_an_alternate_node_to_be_revisited(monkeypatch):
    spec, arena, inventory, view, jobs = prepare(monkeypatch, (2000, 4000, 2000, 2000), (32,)*4,
                                                 FallbackConfig(6, 24, None), count=2)
    case = replay(spec, arena, inventory, view, jobs)
    a, b = case["jobs"]
    recorded = case["rounds"][0]["fallback"]["attempts"]
    assert any(r["job"] == "j1" and r["node"] == "n1" and r["status"] == "REJECTED_HARD_GATE" for r in recorded)
    assert a["start_s"] == 0 and b["start_s"] == a["completion_s"]
    assert a["allocation"]["node"] == b["allocation"]["node"] == "n1"
    assert not case["claims_at_end"] and case["termination"] == "COMPLETE"
