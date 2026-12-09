"""CPU-only execution of the sixteen frozen H3.6 cases."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.budget import search_settings
from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import GIB, ROOT
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_3.run import read, write
from experiments.hera.h3_4.analysis import archive_cohort
from experiments.hera.h3_6.profiles import (FROZEN, digest, inventory, load_measurements, profiles, theory, trace, view)
from hera.catalog import CandidateCatalog


POOL_FIELD = "parent_cpu_budget_basis_points"


def cases(frozen):
    result = [(slots, gamma, policy) for slots, gammas in frozen["matrix"].items()
              for gamma, policies in gammas.items() for policy in policies]
    if len(result) != 16 or len(set(result)) != 16 or frozen["jobs"] != 12:
        raise ValueError("The experiment has exactly sixteen frozen 12-job cases")
    return result


def case_name(key):
    return "--".join(key)


def run_case(key, frozen, measured, measured_hash):
    topology, gamma, policy = key
    cfg = frozen["virtual_inventory"]
    slots = cfg["control_gpus_per_node" if topology == "one_slot" else "gpus_per_node"]
    snapshot = inventory(frozen, measured["normal"]["device"]["sku"], slots)
    records, workload = profiles(frozen, measured, measured_hash, float(gamma))
    submissions = trace(frozen, workload)
    fallback = replace(FallbackConfig(**frozen["fallback"]), time_budget_ms=None)
    spec = {**frozen["execution"], "data_class": frozen["data_class"], "budget_mode": frozen["budget_mode"],
            **{k: frozen[k] for k in ("rubick_cpu_m_per_accounting_unit", "rubick_host_gib_per_accounting_unit")}}
    adapter = "hera" if policy.startswith("HERA") else "arena" if policy.startswith("Arena") else "rubick-fallback"

    def prepare():
        if adapter == "hera":
            catalog = CandidateCatalog(row.template for row in records.values())
            engine = HeraEpisode(snapshot, catalog, {"resnet18_cifar": workload}, spec,
                                 policy=frozen["hera_policy"], retain_candidate_outcomes=False,
                                 settings_overrides={"cpu_cost": 0.0} if policy == "HERA-no-CPU-cost" else None)
        else:
            record = records["normal" if "-normal-" in policy else "cpu-lean"]
            static = view(record)
            catalog = static.catalog()
            if adapter == "arena":
                engine = ArenaAdmissionEpisode(snapshot, static, fallback_config=fallback,
                                               virtual_hardware={"max_mem": cfg["vram_bytes"] / GIB,
                                                                 "max_bw": None, "sm_num": None})
            else:
                engine = RubickEpisode(snapshot, {record.plan_id: record.template}, spec, fallback_config=fallback,
                                       profile_view=static, single_gpu_view=True)
        engine.metadata["experiment_policy"] = policy
        return snapshot, catalog, submissions, engine

    result = run_prepared(spec, topology, adapter, prepare, diagnostics=frozen["diagnostics"],
                          round_log=frozen["round_log"]["mode"], round_sample_limit=frozen["round_log"]["sample_limit"])
    result.update(name=case_name(key), gamma=float(gamma), policy_view=policy, topology=topology, gpu_slots_per_node=slots)
    archive_cohort(result)
    archive_parent(result, snapshot, records, frozen)
    return result


def archive_parent(result, snapshot, records, frozen):
    by_id = {row.plan_id: row.template for row in records.values()}
    limits = {node.parent_cpu_budget.domain_id: node.parent_cpu_budget.capacity.value for node in snapshot.nodes}
    delta = defaultdict(Counter)
    end_clock = result["integral_observation_end_s"]
    delta[0.]
    delta[end_clock]
    for job in result["jobs"]:
        if job["start_s"] is None:
            continue
        row = job["allocation"]
        template = by_id[row["plan_id"]]
        label = template.plan.strategy
        start, end = job["start_s"], job["completion_s"]
        domain, amount = row["parent_cpu_budget_domain"], row[POOL_FIELD]
        assert (row["gpu_count"], row["plan"], row["step_s"], amount) == (
            1, label, template.seconds, frozen["simulation_contract"][POOL_FIELD][label])
        assert domain == f"virtual-{row['node']}/host-parent"
        if result["policy_view"].endswith("view"):
            assert label == ("normal" if "-normal-" in result["policy_view"] else "cpu-lean")
        delta[start][domain] += amount
        if end is not None:
            assert isclose(end - start, job["optimizer_steps"] * row["step_s"], rel_tol=1e-12)
            delta[end][domain] -= amount
    occupied = dict.fromkeys(limits, 0)
    events, integrated, previous = [], 0., 0.
    for at, changes in sorted(delta.items()):
        integrated += (at - previous) * sum(occupied.values())
        for domain, change in changes.items():
            occupied[domain] += change
            assert 0 <= occupied[domain] <= limits[domain]
        events.append({"at_s": at, "by_parent_domain": occupied.copy()})
        previous = at
    assert isclose(integrated, result["raw_reservation_integrals"]["PARENT_CPU_BUDGET"], rel_tol=1e-12)
    if result["termination"] == "COMPLETE":
        assert not any(occupied.values()) and not result["claims_at_end"] and not result["active_leases_at_end"]
    result["cohort"].update(parent_cpu_budget_events=events, parent_cpu_budget_basis_point_seconds=integrated)
    for round_ in result["rounds"]:
        if audit := round_.get("fallback"):
            assert audit["checks"] <= frozen["fallback"]["max_checks_per_round"]
        if result["policy_view"].startswith("Rubick") and "next_previous" in round_:
            active = {j["job_id"]: j["allocation"] for j in result["jobs"] if j["start_s"] is not None
                      and j["start_s"] <= round_["at"] and (j["completion_s"] is None or round_["at"] < j["completion_s"])}
            assert round_["next_previous"]["gpu"] == {owner: [row["native_node"]] for owner, row in active.items()}
            assert {owner: tuple(ids) for owner, ids in round_["next_previous"]["exec_plan"].items()} == {
                owner: (row["plan_id"],) for owner, row in active.items()}


def summarize(result):
    metrics = {k: v["value"] for k, v in result["metrics"].items()}
    rounds = result["rounds"]
    fallback = [r["fallback"] for r in rounds if "fallback" in r]
    decisions = [d for r in rounds for d in r.get("decisions", ())]
    execution = [job["execution_s"] for job in result["jobs"]]
    return {
        **metrics, "topology": result["topology"], "gamma": result["gamma"], "policy": result["policy_view"],
        "mean_execution_s": mean(execution) if None not in execution else None,
        "uncompleted_jobs": result["uncompleted_jobs"], "first_wave_jobs": result["cohort"]["first_wave_jobs"],
        "plan_counts": result["cohort"]["plan_counts"], "gpu_seconds": result["cohort"]["gpu_seconds"],
        "parent_basis_point_seconds": result["cohort"]["parent_cpu_budget_basis_point_seconds"],
        "scheduler_candidate_evaluations": result["scheduler_candidate_evaluations"],
        "native_proposal_statuses": (dict(Counter(d["status"] for d in decisions))
                                     if not result["policy_view"].startswith("HERA") else {}),
        "hera_hard_gate_rejections": dict(sum((Counter(d.get("evaluated_gate_rejections", {}))
                                               for d in decisions), Counter())),
        "hera_round_exhaustion": dict(Counter(r["round_exhaustion"] for r in rounds if r.get("round_exhaustion"))),
        "hera_job_budget_hits": dict(Counter(reason for d in decisions for reason in d.get("limits", ())
                                              if reason in {"JOB_TIME", "ROUND_TIME", "JOB_EVALUATIONS", "ROUND_EVALUATIONS"})),
        "native_fallback_checks": sum(a["checks"] for a in fallback),
        "native_fallback_successes": sum(a["successes"] for a in fallback),
        "native_fallback_round_exhaustion": dict(Counter(a["round_exhaustion"] for a in fallback if a["round_exhaustion"])),
        "retry_events": len(result["retry_events_s"]), "final_claims": result["claims_at_end"],
        "timing": result["timing"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = read(FROZEN)
    if any((out / f"{case_name(key)}.json").exists() for key in cases(frozen)):
        parser.error("Choose a new output directory to preserve previous raw results")
    measured, archive, source_hash = load_measurements(frozen)
    reference = theory(frozen, measured, search_settings("bounded").cpu_cost)
    write(out / "theory.json", reference)
    write(out / "effective_config.json", {"frozen": frozen, "frozen_sha256": digest(FROZEN),
                                         "bounded_search_config": read(ROOT / frozen["search_config"]),
                                         "solo_profiles_sha256": source_hash, "alpha_solo_median": archive["alpha_solo_median"],
                                         "physical_solo_profiles": measured,
                                         "projected_profile_records": {
                                             f"{gamma:.2f}": {k: v.archive() for k, v in profiles(frozen, measured, source_hash, gamma)[0].items()}
                                             for gamma in frozen["gamma"]}})
    rows = {}
    for key in cases(frozen):
        result = run_case(key, frozen, measured, source_hash)
        started = perf_counter_ns()
        write(out / f"{result['name']}.json", result)
        rows[result["name"]] = summarize(result) | {"raw_write_wall_ns": perf_counter_ns() - started}
        print(result["name"], result["termination"], rows[result["name"]]["mean_jct"], flush=True)
    write(out / "summary.json", rows)
    from experiments.hera.h3_6.timeline import render
    render(out, rows)
    write_checksums(out)


def write_checksums(out):
    rows = [f"{digest(p)}  {p.relative_to(out).as_posix()}" for p in sorted(out.rglob("*"))
            if p.is_file() and p.name != "SHA256SUMS.txt"]
    (out / "SHA256SUMS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
