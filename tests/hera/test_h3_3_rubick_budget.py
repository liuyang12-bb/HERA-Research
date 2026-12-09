"""Rubick adapter bounds time on cached paths and refreshes them on release."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from adapters.rubick_fallback import FallbackConfig, feasible_fallback
from experiments.hera.h2_9_2.resource_replay import RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import MANIFEST, ROOT, import_profiles, inventory_and_trace
from experiments.hera.h3_1.run import views


@pytest.mark.parametrize("reads, visits, skips", [([0, 2_000_000], 0, 0),
                                                  ([0, 0, 2_000_000], 1, 0),
                                                  ([0, 0, 0, 2_000_000], 2, 1)])
def test_all_seen_options_still_check_deadline(reads, visits, skips):
    clock = iter(reads)
    decision = {"job": "j", "status": "POLICY_NO_OFFER", "offered_nodes": (), "offered_plan": ()}
    seen = {"j": {("fast", 0), ("fast", 1)}}

    def unexpected(*args):
        pytest.fail("A previously failed candidate was evaluated again")

    starts, audit = feasible_fallback(FallbackConfig(2, 2, 1), [decision], {"j": SimpleNamespace(kind="w")},
                                      {}, {"w": {1: {"id": "fast"}}}, (0, 1), unexpected,
                                      checked=seen, clock=lambda: next(clock))
    assert not starts and audit["checks"] == 0
    assert audit["retry_needed"] and audit["round_exhaustion"] == "ROUND_TIME"
    assert (audit["visited_jobs"], audit["visited_candidates"], audit["seen_skips"]) == (1, visits, skips)
    assert seen == {"j": {("fast", 0), ("fast", 1)}}


def test_rubick_revisits_failed_single_gpu_after_actual_release(monkeypatch):
    config = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    provider, works = import_profiles(config)
    view = views(provider)["common"]
    inventory, trace = inventory_and_trace(config, works, "roomy")
    nodes = []
    for i, node in enumerate(inventory.nodes):
        cpu = 5000 if i == 0 else 2000
        evidence = replace(node.cpu_capacity, value=cpu, certified_upper=cpu, certified_lower=cpu)
        nodes.append(replace(node, cpu_capacity=evidence))
    inventory = replace(inventory, nodes=tuple(nodes))
    first, waiting = trace[:2]
    entries = (first, waiting)
    owner, peer = (entry.job.job_id for entry in entries)
    plans = {key: view.execution(key).template for key in view.allowed_execution_plan_ids}
    spec = {**config["execution"], "rubick_cpu_m_per_accounting_unit": 500,
            "rubick_host_gib_per_accounting_unit": 1}
    episode = RubickEpisode(inventory, plans, spec, fallback_config=FallbackConfig(8, 32, 1000), profile_view=view)
    wide = {entry.job.job_id: episode.offers[entry.kind][2]["id"] for entry in entries}

    def propose(jobs, nodes, previous):
        return {"gpu": {key: [0, 0] if key == owner else [1, 1] for key in jobs},
                "exec_plan": {key: (wide[key],) for key in jobs}}, {"input_jobs": {key: {} for key in jobs}}

    monkeypatch.setattr(episode.official, "optimize", propose)
    result = run_prepared(spec, "single-release-witness", "rubick-fallback",
                          lambda: (inventory, view.catalog(), entries, episode))
    attempts = result["rounds"][0]["fallback"]["attempts"]
    fast = episode.offers[waiting.kind][1]["id"]
    assert any(a["job"] == peer and a["node"] == "n0" and a["plan"] == fast and a["status"].startswith("REJECTED")
               for a in attempts)
    a, b = result["jobs"]
    assert b["start_s"] == a["completion_s"]
    assert b["allocation"]["plan_id"] == fast and b["allocation"]["node"] == "n0"
    assert result["termination"] == "COMPLETE" and not result["claims_at_end"]
