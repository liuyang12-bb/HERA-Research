"""Replay a frozen, 24-job heterogeneous CPU-sensitivity cohort per case."""
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from time import perf_counter_ns

from adapters.arena_admission import ArenaAdmissionEpisode
from adapters.budget import search_settings
from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import GIB, ROOT
from benchmark.replay_diagnostics import SampleLimits
from experiments.hera.h2_9_2.resource_fixture import Submission
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_3.run import read, write
from experiments.hera.h3_6.run import write_checksums
from hera.catalog import CandidateCatalog
from hera.models import Job

from .analysis import archive_run, feasibility, summary, witnesses
from .profiles import FROZEN, audit_profiles, candidate_records, digest, inventory, simulation_source, static_view
from .static import StaticEpisode


def input_rows(scene, cfg):
    rng = Random(scene["seed"])
    trace = []
    for batch in scene["arrival_batches"]:
        labels = [kind for kind in ("low", "middle", "high") for _ in range(batch[kind])]
        rng.shuffle(labels)
        for label in labels:
            steps, size = cfg["optimizer_steps"], cfg["global_batch"]
            trace.append({"job_id": f"j{len(trace):02}", "at_s": batch["at_s"], "workload_type": label,
                          "optimizer_steps": steps, "global_batch": size, "training_samples": steps * size})
    if len(trace) != 24 or any(a["at_s"] > b["at_s"] for a, b in zip(trace, trace[1:])):
        raise ValueError("Need a frozen sorted trace of 24 workloads")
    return trace


def baseline_menu(policy):
    if policy.startswith("HERA-Adaptive"):
        return None
    return "normal" if "Normal" in policy else "cpu-lean"


def run_case(cfg, scene_name, policy, rows, profiles, records, workload, *, diagnostics=None):
    base = read(ROOT / cfg["h3_6_frozen"])
    snap = inventory(cfg, scene_name, profiles["low"]["plans"]["normal"]["device"])
    source = simulation_source()
    entries = tuple(Submission(row["at_s"], row["workload_type"],
                               Job(row["job_id"], workload[row["workload_type"]], row["optimizer_steps"], source))
                    for row in rows)
    spec = {**base["execution"], "budget_mode": cfg["budget_mode"], "data_class": cfg["data_class"],
            **{k: base[k] for k in ("rubick_cpu_m_per_accounting_unit", "rubick_host_gib_per_accounting_unit")}}
    fallback = replace(FallbackConfig(**base["fallback"]), time_budget_ms=None)
    settings = search_settings(cfg["budget_mode"])
    menu = baseline_menu(policy)
    view = static_view(records, menu) if menu else None
    catalog = view.catalog() if view else CandidateCatalog(r.template for plans in records.values() for r in plans.values())
    allowed_ids = tuple(sorted(t.plan.plan_id for plans in catalog.full.values() for t in plans))
    system = ("hera" if policy.startswith("HERA-") else "arena" if policy.startswith("Arena-") else
              "rubick-fallback" if policy.startswith("Rubick-") else "fifo")

    def prepare():
        if system == "hera":
            engine = HeraEpisode(snap, catalog, workload, spec, policy=cfg["policy"], retain_candidate_outcomes=False,
                                 settings_overrides={"cpu_cost": 0.} if policy.endswith("no-CPU-cost") else None)
        elif system == "arena":
            engine = ArenaAdmissionEpisode(snap, view, fallback_config=fallback, virtual_hardware={
                "max_mem": cfg["contract"]["vram_bytes_per_gpu"] / GIB, "max_bw": None, "sm_num": None})
        elif system == "rubick-fallback":
            engine = RubickEpisode(snap, {key: view.execution(key).template for key in allowed_ids}, spec,
                                   fallback_config=fallback, profile_view=view, single_gpu_view=True,
                                   native_model_names={kind: work.model_revision for kind, work in workload.items()})
        else:
            engine = StaticEpisode(snap, view, settings, policy)
        engine.metadata.update(experiment_policy=policy, experiment_plan_ids=allowed_ids,
                               comparison_menu=menu or "extended-normal-and-lean")
        return snap, catalog, entries, engine

    diagnostic_mode = cfg["diagnostics"] if diagnostics is None else diagnostics
    limits = SampleLimits(cfg["scenes"][scene_name]["seed"], 3, 4, 24, 8) if diagnostic_mode == "sampled" else None
    result = run_prepared(spec, scene_name, system, prepare, diagnostics=diagnostic_mode, sample_limits=limits,
                          round_log=cfg["round_log_mode"], round_sample_limit=cfg["round_sample_limit"])
    result.update(experiment_policy=policy, comparison_menu=menu or "extended-normal-and-lean",
                  input_seed=cfg["scenes"][scene_name]["seed"])
    archive_run(result, records, rows, profiles, snap)
    if policy == "HERA-Adaptive":
        result["offline_decision_witnesses"] = witnesses(snap, catalog, entries, result, cfg["decision_witnesses_max"])
    return result


def preflight(cfg, out):
    profiles = audit_profiles(cfg)
    records, workload = candidate_records(cfg, profiles)
    traces = {scene: input_rows(spec, cfg) for scene, spec in cfg["scenes"].items()}
    reference_device = profiles["low"]["plans"]["normal"]["device"]
    gate_checks = {}
    for scene, rows in traces.items():
        snapshot = inventory(cfg, scene, reference_device)
        if sum(len(node.gpus) for node in snapshot.nodes) != cfg["contract"]["gpu_slots_total"]:
            raise ValueError("A scenario changed its total GPU budget")
        entries = [Submission(r["at_s"], r["workload_type"],
                              Job(r["job_id"], workload[r["workload_type"]], r["optimizer_steps"], simulation_source())) for r in rows]
        gate_checks[scene] = feasibility(snapshot, records, entries)
    if traces["A-roomy"] != traces["B-tight"]:
        raise ValueError("Topology control needs the same exact jobs and order")
    write(out / "source_profiles.json", profiles)
    write(out / "frozen_traces.json", traces)
    write(out / "feasibility_matrix.json", gate_checks)
    write(out / "effective_config.json", {
        "frozen": cfg, "frozen_sha256": digest(FROZEN), "wall_clock_limits_enabled_in_replay": False,
        "execution_settings": read(ROOT / cfg["h3_6_frozen"])["execution"],
        "configured_bounded_search": asdict(search_settings("bounded")),
        "views": {plan: static_view(records, plan).describe() for plan in ("normal", "cpu-lean")},
        "projected_records": {label: {name: row.archive() for name, row in plans.items()} for label, plans in records.items()},
    })
    return profiles, records, workload, traces


def execute(out, cfg, *, resume=False):
    if cfg["budget_mode"] != "deterministic_replay" or cfg["diagnostics"] != "off":
        raise ValueError("The formal H3.7 matrix is deterministic with diagnostics off")
    omitted = {tuple(case) for case in cfg["run_accounting"]["omit"]}
    matrix = [(scene, policy) for scene in cfg["scenes"] for policy in cfg["policy_order"]
              if (scene, policy) not in omitted]
    count = len(matrix) + int(bool(cfg["run_accounting"]["initial_attempt"]))
    if count > cfg["max_cases"] or cfg["max_cases"] != 40:
        raise ValueError("H3.7 allows at most forty workload replays")
    out.mkdir(parents=True, exist_ok=True)
    if resume:
        effective = read(out / "effective_config.json")
        if effective["frozen"] != cfg or effective["frozen_sha256"] != digest(FROZEN):
            raise ValueError("A resume cannot change the frozen inputs")
        profiles = audit_profiles(cfg)
        records, workload = candidate_records(cfg, profiles)
        traces = {scene: input_rows(spec, cfg) for scene, spec in cfg["scenes"].items()}
        if traces != read(out / "frozen_traces.json") or profiles != read(out / "source_profiles.json"):
            raise ValueError("A resume cannot change the trace or source evidence")
    else:
        if (out / "effective_config.json").exists():
            raise ValueError("Use a fresh output path or explicitly resume the existing frozen batch")
        profiles, records, workload, traces = preflight(cfg, out)
    cases = {}
    for scene, policy in matrix:
        key = f"{scene}--{policy}"
        path = out / f"{key}.json"
        if resume and path.exists():
            case = read(path)
            if (case["condition"], case["experiment_policy"], case["input_seed"]) != (scene, policy, cfg["scenes"][scene]["seed"]):
                raise ValueError(f"Existing result has a conflicting identity: {key}")
            cases[key] = summary(case) | {"result_write_wall_ns": None}
            print(key, "REUSED_ARCHIVE", cases[key]["mean_jct"], flush=True)
            continue
        log_path = out / f"{key}.native.log"
        with log_path.open("w", encoding="utf-8") as log, redirect_stdout(log):
            case = run_case(cfg, scene, policy, traces[scene], profiles, records, workload)
        if log_path.stat().st_size == 0:
            log_path.unlink()
        started = perf_counter_ns()
        write(path, case)
        cases[key] = summary(case) | {"result_write_wall_ns": perf_counter_ns() - started}
        print(key, case["termination"], cases[key]["mean_jct"], flush=True)
    write(out / "summary.json", cases)
    from .plots import render
    render(out, cases, cfg)
    write_checksums(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Keep valid existing results for this frozen batch")
    args = parser.parse_args()
    execute(args.out.resolve(), read(FROZEN), resume=args.resume)


if __name__ == "__main__":
    main()
