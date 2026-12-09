"""Named lightweight modes preserve host-aware checks and bound ordinary replay logs."""
from dataclasses import replace

from experiments.hera.h2_8.fixture import GIB, SOURCE, make_inventory, template, workload
from experiments.hera.h2_9_2 import resource_replay
from hera.catalog import CandidateCatalog, certified
from hera.models import Job, Unit
from hera.scheduler.scalable import COMPLETION_NO_FRAGMENTATION, NO_FRAGMENTATION


def test_new_forecast_falls_back_to_lightweight_host_aware_choice(monkeypatch):
    inventory = make_inventory(1, 2, "roomy")
    (node,) = inventory.nodes
    inventory = replace(inventory, nodes=(replace(node, cpu_capacity=certified(6000, Unit.MILLICORES, SOURCE),
                                                  ram_capacity=certified(24 * GIB, Unit.RAM_BYTES, SOURCE)),))
    work = workload(0)
    single = template(work, "sim-A", 1, 1000, 4, 100, pcie=False)
    wide = template(work, "sim-A", 2, 2000, 8, 50, pcie=False)
    catalog = CandidateCatalog((single, wide))
    spec = {"budget_mode": "deterministic_replay"}
    focus = Job("focus", work, 1, SOURCE)
    missing = Job("missing", workload(1), 1, SOURCE)
    works = {"focus": work}
    sample = {"jobs": ("focus",), "records_per_episode": 1, "options_per_job": 4,
              "waiting_per_record": 2, "running_per_record": 2}

    def unexpected(*args, **kwargs):
        raise AssertionError("The lightweight path built unused fragmentation probes")

    legacy = resource_replay.HeraEpisode(inventory, catalog, works, spec, policy="legacy")
    legacy.scheduler.queue.submit_batch(0, ((focus, 0),))
    old_starts, _ = legacy.scheduler.schedule(0)
    assert old_starts[0][1].template == single

    monkeypatch.setattr(resource_replay, "probes", unexpected)
    for mode in (NO_FRAGMENTATION, COMPLETION_NO_FRAGMENTATION):
        episode = resource_replay.HeraEpisode(inventory, catalog, works, spec, policy=mode, decision_sample=sample)
        scheduler = episode.scheduler
        assert scheduler.config == replace(legacy.scheduler.config, fragmentation_cost=0)
        scheduler.queue.submit_batch(0, ((focus, 0), (missing, 0)))
        starts, audit = scheduler.schedule(0)
        row = audit["decisions"][0]
        assert starts[0][1].template == wide
        assert row["fragmentation_calls"] == 0 and scheduler.queue.pending_ids == (missing.job_id,)
        terms = row["score_sample"][0]
        assert terms["cpu_term"] > 0 and terms["ram_term"] > 0
        hard_start = episode.ledger.snapshot().usage()
        assert hard_start and len(starts) == 1
        if mode == COMPLETION_NO_FRAGMENTATION:
            assert row["completion"]["status"] == "NO_FRAGMENTATION_FALLBACK"
            assert row["completion"]["reason"] == "WAITING_STEP_TIME_UNAVAILABLE"
        episode.release(focus.job_id)
        assert not episode.ledger.snapshot().usage()


def test_bounded_round_log_reads_only_the_prefix():
    class LimitedCollection:
        def __len__(self):
            return 1000

        def __iter__(self):
            yield from ("a", "b", "c")
            raise AssertionError("A bounded snapshot attempted an extra read")

    actual = resource_replay.round_population(LimitedCollection(), LimitedCollection(), "bounded", 3)
    assert actual == {"waiting_count_after": 1000, "running_count_after": 1000,
                      "waiting_sample_after": ["a", "b", "c"], "running_sample_after": ["a", "b", "c"]}
    assert resource_replay.round_population({"a": 1}, {"z": 1, "b": 1}, "full", 0) == {
        "waiting_after": ["a"], "running_after": ["b", "z"]}
