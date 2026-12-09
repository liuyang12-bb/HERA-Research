"""Exercise the adapter's resume cursor through actual shared execution events."""
from dataclasses import replace
import json

from adapters.rubick_fallback import FallbackConfig
from experiments.hera.h2_9_2.resource_replay import RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import MANIFEST, ROOT, import_profiles, inventory_and_trace
from experiments.hera.h3_1.run import views


def test_rubick_idle_retry_reaches_single_gpu_after_host_rejections(monkeypatch):
    config = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    provider, works = import_profiles(config)
    view = views(provider)["common"]
    inventory, trace = inventory_and_trace(config, works, "roomy")
    inventory = replace(inventory, nodes=tuple(
        replace(node, cpu_capacity=replace(node.cpu_capacity, value=4000, certified_lower=4000, certified_upper=4000))
        for node in inventory.nodes
    ))
    entry = replace(trace[1], arrival=0)
    owner = entry.job.job_id
    plans = {key: view.execution(key).template for key in view.allowed_execution_plan_ids}
    spec = {**config["execution"], "rubick_cpu_m_per_accounting_unit": 500,
            "rubick_host_gib_per_accounting_unit": 1}
    episode = RubickEpisode(inventory, plans, spec, fallback_config=FallbackConfig(6, 2, 1000), profile_view=view)
    wide = episode.offers[entry.kind][2]["id"]

    def propose(jobs, nodes, previous):
        return {"gpu": {owner: [0, 0]}, "exec_plan": {owner: (wide,)}}, {"input_jobs": {owner: {}}}

    monkeypatch.setattr(episode.official, "optimize", propose)
    case = run_prepared(spec, "one-job-host-limit", "rubick-fallback",
                        lambda: (inventory, view.catalog(), (entry,), episode))
    assert case["rounds"][0]["fallback"]["round_exhaustion"] == "ROUND_CHECKS"
    assert case["rounds"][0]["status_after_admission"][owner] == "PENDING"
    assert case["rounds"][0]["next_previous"]["gpu"] == {}
    assert all(item["status"] == "REJECTED_HARD_GATE" for item in case["rounds"][0]["fallback"]["attempts"])
    first = {(item["plan"], item["node"]) for item in case["rounds"][0]["fallback"]["attempts"]}
    second = {(item["plan"], item["node"]) for item in case["rounds"][1]["fallback"]["attempts"]}
    assert not first & second
    assert case["retry_events_s"] == [spec["retry_delay_s"]]
    assert case["jobs"][0]["allocation"]["gpu_count"] == 1
    assert case["jobs"][0]["start_s"] == spec["retry_delay_s"]
    assert case["termination"] == "COMPLETE"
    assert not case["claims_at_end"] and not case["active_leases_at_end"]
