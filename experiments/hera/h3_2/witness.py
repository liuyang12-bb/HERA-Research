"""Recover a bounded scoring witness from accepted allocations in an archived case."""
from dataclasses import asdict

from experiments.hera.h2_9_2.resource_replay import HeraEpisode
from experiments.hera.h3_1.profiles import import_profiles
from experiments.hera.h3_1.run import views
from experiments.hera.h3_2.inputs import inputs
from hera.search.budget import SearchBudgetManager
from hera.search.placement import PlacementTemplate


def cpu_tight_j04(config, frozen, raw, variant):
    provider, works = import_profiles(config)
    menu = views(provider)["common"]
    inventory, trace = inputs(config, frozen, works, "cpu-tight")
    catalog = menu.catalog()
    jobs = {entry.job.job_id: entry.job for entry in trace}
    target = "j04"
    (record,) = (job for job in raw["jobs"] if job["job_id"] == target)
    at = record["start_s"]
    (round_,) = (row for row in raw["rounds"] if row["at"] == at)
    earlier = set()
    for row in round_["decisions"]:
        if row["job"] == target and row["status"] == "STARTED":
            break
        if row["status"] == "STARTED":
            earlier.add(row["job"])
    else:
        raise ValueError("No admission decision for archived witness")
    started = [row for row in raw["jobs"] if row["start_s"] is not None
               and (row["start_s"] < at or row["job_id"] in earlier)]
    def predicted_release(row):
        return row["start_s"] + row["optimizer_steps"] * row["allocation"]["step_s"]

    active = [row for row in started if predicted_release(row) > at]
    started_ids = {row["job_id"] for row in started}
    waiting = [row["job_id"] for row in raw["jobs"] if row["arrival_s"] <= at and row["job_id"] not in started_ids]
    limits = frozen["decision_sample_limits"]
    assert max(len(waiting), len(active)) <= len(trace) == 12

    # This is a standalone ledger and one ranking call. The replay's executor and logs never change.
    engine = HeraEpisode(inventory, catalog, works, {"budget_mode": "deterministic_replay"},
                         settings_overrides=frozen["ablation_overrides"].get(variant),
                         retain_candidate_outcomes=False)
    scheduler = engine.scheduler
    with engine.ledger.read() as state:
        for row in active:
            binding = row["allocation"]
            profile = menu.execution(binding["plan_id"]).template
            (group,) = profile.plan.gpu.groups
            devices = tuple(state.resource_maps[1][gpu][1] for gpu in binding["gpu_ids"])
            place = PlacementTemplate(((group.role, binding["node"], devices),), ())
            instance = profile.bind(jobs[row["job_id"]], place.bind(profile, state), state)
            engine.ledger.reserve_and_commit(instance.allocation, state.generation)
        result = scheduler.search.search(jobs[target], SearchBudgetManager(scheduler.config),
                                         sample_limit=limits["options_per_job"], retain_outcomes=False)
    assert result.selected is not None
    assert result.selected.template.plan.plan_id == record["allocation"]["plan_id"]
    assert result.selected.allocation.placement.placement_id == record["allocation"]["placement_id"]
    return {"kind": "OFFLINE_RECONSTRUCTION_OF_ONE_RECORDED_DECISION", "case": variant, "job": target, "at_s": at,
            "waiting": waiting[:limits["waiting_per_record"]], "waiting_total": len(waiting),
            "running_release_s": [[row["job_id"], predicted_release(row)] for row in active[:limits["running_per_record"]]],
            "running_total": len(active), "selected": record["allocation"], "score_sample": result.audit["score_sample"],
            "search_settings": asdict(scheduler.config)}
