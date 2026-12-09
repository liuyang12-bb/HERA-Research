"""Differential forecast tests on tiny real placements and a fixed queued cohort."""
from dataclasses import replace

import pytest

from adapters.budget import search_settings
from experiments.hera.h2_8.fixture import SOURCE, make_inventory, template, workload
from hera.catalog import CandidateCatalog, certified
from hera.models import Job, Unit
from hera.scheduler.scalable import ScalableScheduler
from hera.search.budget import SearchBudgetManager
from hera.search.completion import CompletionLimits, CompletionObjective, ForecastChecks


def fixture(dual_s):
    work = workload(0)
    inventory = make_inventory(1, 2, "roomy")
    one = template(work, "sim-A", 1, 1000, 4, 100, pcie=False)
    two = template(work, "sim-A", 2, 1000, 4, dual_s, pcie=False)
    settings = search_settings("deterministic_replay")
    return inventory, work, one, two, settings


@pytest.mark.parametrize("dual_s", [50, 90])
def test_cached_and_reference_agree_on_each_complete_trial_and_selection(dual_s):
    inventory, work, one, two, settings = fixture(dual_s)
    catalog = CandidateCatalog((one, two))
    scheduler = ScalableScheduler(inventory, catalog, (), settings)
    focus = Job("focus", work, 1, SOURCE)
    waiting = (Job("short", work, 1, SOURCE), Job("long", work, 3, SOURCE))
    rows = []
    for deduplicate in (False, True):
        objective = CompletionObjective(inventory, catalog, CompletionLimits(), deduplicate=deduplicate)

        def compare(finalists, budget, state):
            selected, audit, counts = objective.compare(focus, finalists, budget, state, 0, waiting, (), sample=True)
            rows.append((selected, audit, counts))
            return selected, audit, counts

        scheduler.search.search(focus, SearchBudgetManager(settings), compare=compare)

    (reference, prior, old), (optimized, current, new) = rows
    assert reference.key == optimized.key
    assert prior["status"] == current["status"] == "COMPARED"
    assert prior["options"] == current["options"]
    assert prior["options"][0]["waiter_completion_s"]["short"] != prior["options"][0]["waiter_completion_s"]["long"]
    assert old.events == new.events and new.events > 0
    assert new.static_cache_hits == 2
    assert new.dynamic_failure_hits > 0
    assert new.static < old.static and new.dynamic < old.dynamic
    assert not scheduler.ledger.snapshot().usage()


def test_static_streams_distinguish_requirements_and_placement_applicability():
    inventory, work, one, _, settings = fixture(50)
    altered = replace(one, ranks=(replace(one.ranks[0], cpu=certified(2000, Unit.MILLICORES, SOURCE)),),
                      allowed_placements=frozenset({"restricted:test"}))
    assert altered.plan.plan_id == one.plan.plan_id
    catalog = CandidateCatalog((one, altered))
    objective = CompletionObjective(inventory, catalog, CompletionLimits(), deduplicate=True)
    checks = ForecastChecks(SearchBudgetManager(replace(settings, pareto=False)).start_job(), 112)
    streams = {}
    first = objective._options(Job("first", work, 1, SOURCE), checks, streams)
    second = objective._options(Job("second", work, 2, SOURCE), checks, streams)
    assert len(streams) == 2 and checks.static_cache_hits == 2
    assert first[0][1] is not first[1][1]
    assert all(x[1] is y[1] and x[2] is y[2] for x, y in zip(first, second, strict=True))
