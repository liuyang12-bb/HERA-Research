"""Behavioral checks for completion seconds, shadow capacity, and scheduler budgets."""
from dataclasses import replace

import pytest

from adapters.budget import search_settings
from experiments.hera.h2_8.fixture import GIB, SOURCE, make_inventory, probes, template, workload
from hera.catalog import CandidateCatalog, certified
from hera.models import Job, Unit
from hera.scheduler.scalable import ScalableScheduler, Submission, replay
from hera.search.completion import CompletionLimits


def setup(*, double_s=50, cpu=10000, ram=40, single_rank=(1000, 4), double_rank=(1000, 4),
          completion=True, limit=None):
    inventory = make_inventory(1, 2, "roomy")
    (node,) = inventory.nodes
    node = replace(node, cpu_capacity=certified(cpu, Unit.MILLICORES, SOURCE),
                   ram_capacity=certified(ram * GIB, Unit.RAM_BYTES, SOURCE))
    inventory = replace(inventory, nodes=(node,))
    work = workload(0)
    single = template(work, "sim-A", 1, *single_rank, 100, name="single", pcie=False)
    double = template(work, "sim-A", 2, *double_rank, double_s, name="double", pcie=False)
    catalog = CandidateCatalog((single, double))
    settings = search_settings("deterministic_replay")
    if limit is not None:
        settings = replace(settings, max_candidates_per_job=limit)
    pool = probes(inventory, catalog, settings, limit_per_plan=8, job_types=(work,))
    engine = ScalableScheduler(inventory, catalog, pool, settings,
                               completion_limits=CompletionLimits() if completion else None)
    return engine, work, single, double


def drive(engine, work, count):
    trace = [Submission(0, Job(f"j{i}", work, 1, SOURCE)) for i in range(count)]
    return replay(engine, trace, horizon_seconds=500, retry_seconds=1, max_idle_retries=3)


def test_single_job_chooses_fast_plan_despite_probe():
    legacy, work, single, fast = setup(completion=False)
    new, *_ = setup()
    _, _, old_jobs = drive(legacy, work, 1)
    summary, rounds, new_jobs = drive(new, work, 1)
    assert old_jobs[0]["plan"] == single.plan.plan_id
    assert new_jobs[0]["plan"] == fast.plan.plan_id
    assert summary["mean_jct"] == 50
    assert rounds[0]["decisions"][0]["completion"]["status"] == "OWN_COMPLETION"


@pytest.mark.parametrize("double_s, first, finish, mean", [(50, "double", [50, 100], 75),
                                                       (90, "single", [100, 100], 100)])
def test_compare_serial_and_concurrent_completion(double_s, first, finish, mean):
    engine, work, single, double = setup(double_s=double_s)
    summary, rounds, jobs = drive(engine, work, 2)
    assert jobs[0]["plan"] == {"single": single, "double": double}[first].plan.plan_id
    assert [job["finished"] for job in jobs] == finish
    assert summary["mean_jct"] == mean
    assert rounds[0]["decisions"][0]["completion"]["status"] == "COMPARED"
    assert not engine.ledger.snapshot().usage()


@pytest.mark.parametrize("capacity, requirements", [
    ({"cpu": 5000}, {"single_rank": (3500, 4), "double_rank": (2000, 4)}),
    ({"ram": 12}, {"single_rank": (1000, 7), "double_rank": (1000, 5)}),
])
def test_shadow_and_real_admission_both_respect_host_capacity(capacity, requirements):
    engine, work, _, double = setup(double_s=90, **capacity, **requirements)
    summary, rounds, jobs = drive(engine, work, 2)
    assert rounds[0]["decisions"][0]["completion"]["status"] == "COMPARED"
    assert jobs[0]["plan"] == double.plan.plan_id
    assert jobs[1]["start"] == 90
    assert summary["completed"] == 2
    assert not engine.ledger.snapshot().usage()


def test_completion_budget_is_shared_and_falls_back_without_advancing_ledger():
    engine, work, *_ = setup(limit=4)
    summary, rounds, jobs = drive(engine, work, 2)
    first = rounds[0]["decisions"][0]
    assert first["completion"]["status"] == "LEGACY_FALLBACK"
    assert first["completion"]["reason"] == "JOB_EVALUATIONS"
    assert first["feasibility_calls"] + first["shadow_checks"] == 4
    assert all(earlier["at"] < later["at"] for earlier, later in zip(rounds, rounds[1:]))
    assert summary["completed"] == 2 and all(j["finished"] is not None for j in jobs)
    performed = [event.action for event in engine.ledger.audit_log()]
    assert performed.count("RESERVE") == performed.count("COMMIT") == performed.count("RELEASE") == 2
    assert not engine.ledger.snapshot().usage()


def test_unknown_waiter_does_not_supply_zero_cost():
    engine, work, single, _ = setup()
    missing = Job("missing", workload(6), 1, SOURCE)
    engine.queue.submit_batch(0, ((Job("j0", work, 1, SOURCE), 0), (missing, 0)))
    starts, row = engine.schedule(0)
    assert starts[0][1].template == single
    first = row["decisions"][0]["completion"]
    assert first["status"] == "LEGACY_FALLBACK"
    assert first["reason"] == "WAITING_STEP_TIME_UNAVAILABLE"
    assert engine.queue.pending_ids == (missing.job_id,)
