"""Inventory public Rubick profiles and replay a bounded CPU model query."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
from itertools import product
import json
import math
import os
import runpy
from pathlib import Path
import subprocess
import sys


PIN = "80e85248c65c1ae231e2cf8bbfe0918b7af45c98"
FIELDS = ("source", "source_line", "evidence_kind", "model", "gpu_sku", "placement",
          "nodes", "gpus", "cpu_threads_per_gpu", "cpu_request_total", "bandwidth_input",
          "plan", "raw_strategy_flags", "zero_type", "global_or_profile_batch",
          "iter_time_s", "iter_time_ms", "status")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def put_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def time_status(value):
    return "POSITIVE" if math.isfinite(float(value)) and float(value) > 0 else "INVALID"


def placement_counts(placement):
    counts = tuple(int(digit) for digit in placement)
    if not counts or not all(counts):
        raise ValueError(f"Unsupported packed placement: {placement!r}")
    return len(counts), sum(counts)


def inventory(rubick):
    rows, inputs = [], {}

    def source(path):
        relative = path.relative_to(rubick).as_posix()
        inputs[relative] = sha256(path.read_bytes()).hexdigest()
        return relative

    for file in sorted(rubick.glob("simulator/traces/*/placements.csv")):
        label = source(file)
        for number, r in enumerate(read_csv(file), start=2):
            nodes, gpus = placement_counts(r["placement"])
            rows.append(dict(source=label, source_line=number, evidence_kind="PUBLISHED_PROFILE",
                             model=file.parent.name, placement=r["placement"], nodes=nodes, gpus=gpus,
                             cpu_threads_per_gpu=r.get("cpu_threads"), plan=r["exec_plan"],
                             iter_time_s=r["iter_time"], status=time_status(r["iter_time"])))
    profile_root = rubick / "artifact/71_performance_model/model/profile"
    for file in sorted(profile_root.glob("*/config.csv")):
        label = source(file)
        measurements = file.with_name("data.csv")
        source(measurements)
        configs, timings = read_csv(file), read_csv(measurements)
        for number, (conf, time) in enumerate(zip(configs, timings, strict=True), start=2):
            plan = {"0": "DP", "1": "ZeRO-Offload", "2": "ZeRO-DP"}[conf["zero_type"]]
            rows.append(dict(source=label, source_line=number, evidence_kind="CALIBRATION_PROFILE",
                             model=file.parent.name, nodes=conf["nodes"], gpus=conf["gpus"],
                             cpu_threads_per_gpu=conf["num_cpu_threads"],
                             plan=plan, raw_strategy_flags=time["strategy"], zero_type=conf["zero_type"],
                             global_or_profile_batch=conf["batch_size"],
                             iter_time_ms=time["iter_time"], status=time_status(time["iter_time"])))
    history = profile_root / "history.csv"
    source(history)
    for file in sorted(rubick.glob("simulator/workloads/*.csv")):
        label = source(file)
        for number, r in enumerate(read_csv(file), start=2):
            rows.append(dict(source=label, source_line=number, evidence_kind="WORKLOAD_REQUEST",
                             model=r["application"], gpus=r["num_gpus"], cpu_request_total=r["num_cpus"],
                             bandwidth_input=r["bandwidth"], plan=r["exec_plan"], status="REQUEST"))
    for glob in ("sched/models/*.py", "sched/morphling_sched/*.py",
                 "benchmark/models/**/ds_offload*.json", "simulator/simulator.py",
                 "sched/applications.py", "artifact/71_performance_model/model/validate_bert.py",
                 "artifact/71_performance_model/model/utils.py"):
        for file in sorted(rubick.glob(glob)):
            source(file)
    duplicate_calibration = {}
    for name in ("config.csv", "data.csv"):
        duplicate_calibration[name] = (profile_root / "llama7b" / name).read_bytes() == (
            profile_root / "llama30b" / name).read_bytes()
    stats = {
        "coverage_counts": dict(Counter(r["evidence_kind"] for r in rows)),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "rows_by_source": dict(Counter(r["source"] for r in rows)),
        "rows_by_model_and_evidence": {
            kind: dict(Counter(r["model"] for r in rows if r["evidence_kind"] == kind))
            for kind in sorted({r["evidence_kind"] for r in rows})
        },
        "published_profile_gpu_counts": sorted({int(r["gpus"]) for r in rows
                                                if r["evidence_kind"] == "PUBLISHED_PROFILE"}),
        "published_profile_cpu_tagged_rows": sum(bool(r.get("cpu_threads_per_gpu")) for r in rows
                                                  if r["evidence_kind"] == "PUBLISHED_PROFILE"),
        "profile_gpu_sku_observed_rows": sum(bool(r.get("gpu_sku")) for r in rows),
        "profile_bandwidth_observed_rows": sum(bool(r.get("bandwidth_input")) for r in rows
                                               if r["evidence_kind"] != "WORKLOAD_REQUEST"),
        "llama7b_vs_llama30b_identical_calibration_inputs": duplicate_calibration,
        "history_coefficient_rows": len(read_csv(history)),
    }
    return rows, inputs, stats


def make_model(name):
    from morphling_sched.performance_model import PerformanceModel
    from morphling_sched.profile_forward import CUDA_ENV, build_model

    if CUDA_ENV:
        raise RuntimeError("CPU audit requires upstream CUDA_ENV=False")
    config = getattr(import_module(f"models.{name}"), name)(name)
    forward, _, ps = build_model(name, config.hidden_size, config.num_attention_heads,
                                  config.num_hidden_layers, 1)
    sequence_hidden = config.sequence_length * config.hidden_size * config.num_hidden_layers
    return PerformanceModel(name, ps, config.local_bsz, forward, sequence_hidden,
                            config.num_hidden_layers, config.max_dp_atom_bsz,
                            config.max_mp_atom_bsz, config.avail_placement,
                            config.env_params, config.perf_params)


def replay_model(name, cfg):
    from morphling_sched.pred_throughput import _predict_offload_time, _predict_optimize_time

    model = make_model(name)
    fn = model.get_throughput_fn()
    rows = []
    for gpu, threads, bandwidth in product(cfg["gpu_counts"], cfg["threads_per_gpu"], cfg["bandwidth_inputs"]):
        raw, strategy = model.get_plan_with_fixed_res(gpu, threads, bandwidth)
        stored, stored_strategy, requested = model.res_matrix[gpu][threads][bandwidth]
        rows.append({"model": name, "status": "PREDICTED" if raw > 0 else "INFEASIBLE",
                     "gpus": gpu, "threads_per_gpu": threads, "bandwidth_input": bandwidth,
                     "raw_samples_per_s": float(raw), "raw_strategy": list(strategy),
                     "stored_samples_per_s": float(stored), "stored_strategy": list(stored_strategy),
                     "stored_resources": requested})

    gpu, bandwidth = cfg["forced_gpu_count"], cfg["forced_bandwidth"]
    divisor = {2: 1.8, 4: 3.2, 8: 5.8}.get(gpu, 1) if name == "bert" else gpu
    forward = model.forward_time / divisor
    fixed = {}
    for zero in ("", "zero-dp", "zero-offload"):
        _, strategy, accepted = model.transform_strategy(("DP", "ga", zero), gpu)
        if not accepted:
            continue
        records = []
        for threads in cfg["threads_per_gpu"]:
            time_ms = float(fn.throughput(model.ps, forward, gpu, model.local_bsz, threads,
                                         bandwidth, model.seq_hid, strategy, output_iter_time=True))
            opt_ms = float(_predict_optimize_time(model.perf_params, gpu, model.ps, threads,
                                                 strategy.zero_type, 0))
            xfer_ms = float(_predict_offload_time(model.env_params, model.ps / gpu,
                                                 strategy.zero_type))
            records.append({"threads_per_gpu": threads, "iteration_ms": time_ms,
                            "optimizer_ms": opt_ms, "offload_transfer_ms": xfer_ms})
        fixed[zero or "DP"] = records
    for family, records in fixed.items():
        if family == "zero-offload":
            normalized = [p["optimizer_ms"] * p["threads_per_gpu"] for p in records]
            assert all(math.isclose(p, normalized[0], rel_tol=1e-12) for p in normalized)
            assert records[0]["iteration_ms"] > records[-1]["iteration_ms"]
        else:
            assert len({p["iteration_ms"] for p in records}) == 1
    dim1, dim2 = cfg["equal_nonzero_bandwidth_inputs"]
    observations = {(r["gpus"], r["threads_per_gpu"], r["bandwidth_input"]): r["raw_samples_per_s"]
                    for r in rows}
    bandwidth_pairs = [(gpu_key, cpu) for gpu_key in cfg["gpu_counts"] for cpu in cfg["threads_per_gpu"]
                       if observations[(gpu_key, cpu, dim1)] > 0]
    assert all(observations[(g, c, dim1)] == observations[(g, c, dim2)] for g, c in bandwidth_pairs)
    placement_probe = None
    if name == cfg["three_d_model"]:
        placement = cfg["three_d_placement"]
        nodes, gpu = placement_counts(placement)
        _, candidates, allowed = model.transform_strategy(("TP/PP", "ga", ""), gpu, placement)
        assert allowed and candidates
        result_a = model.get_plan_with_fixed_res(gpu, 1, dim1, placement)
        entry_a = tuple(model.res_matrix_3D[placement])
        result_b = model.get_plan_with_fixed_res(gpu, cfg["threads_per_gpu"][-1], dim2, placement)
        entry_b = tuple(model.res_matrix_3D[placement])
        assert entry_a == entry_b and entry_a[0] > 0
        placement_probe = {"placement": placement, "nodes": nodes, "gpus": gpu,
                           "allowed_strategy_count": len(candidates),
                           "best_3d_samples_per_s": float(entry_a[0]), "best_3d_plan": entry_a[1],
                           "returned_dp_calls": [[float(t), list(plan)] for t, plan in (result_a, result_b)]}
    return {"resource_grid": rows, "fixed_strategy": fixed,
            "equal_nonzero_bandwidth_pairs": len(bandwidth_pairs), "placement_probe": placement_probe}


def replay_trace(cfg):
    from applications import APPLICATIONS

    app = APPLICATIONS[cfg["trace_model"]]
    placement = tuple(map(int, cfg["trace_placement"]))
    exact_plan = cfg["trace_plan"]
    plan_missing = cfg["trace_missing_plan"]
    exact = app.get_throughput(placement, exact_plan)
    missing = app.get_throughput(placement, plan_missing)
    assert float(exact[-1]) > 0 and list(exact) == list(missing)
    assert all(float(v) == float(o) for v, o in zip(
        exact, app.get_throughput(placement, exact_plan, 8), strict=True))
    interpolated = None
    trace_keys = set(app.placements.placement)
    for shape in product(range(1, 5), repeat=3):
        canonical = min(shape[i:] + shape[:i] for i in range(len(shape)))
        packed = int("".join(map(str, canonical)))
        if packed in trace_keys:
            continue
        candidate = app.get_throughput(shape, exact_plan)
        if all(map(math.isfinite, map(float, candidate))) and float(candidate[-1]) > 0:
            interpolated = {"placement": "".join(map(str, canonical)),
                            "status": "INTERPOLATED", "iteration_s": float(candidate[-1])}
            break
    assert interpolated is not None
    return {"model": cfg["trace_model"], "placement": cfg["trace_placement"],
            "interpolation_example": interpolated,
            "exact_plan": exact_plan, "missing_plan_falls_back_to_ga": plan_missing,
            "exact_iter_time_s": float(exact[-1]), "fallback_iter_time_s": float(missing[-1]),
            "lookup_unchanged_with_num_cpus_8": True}


def replay_bert_validation(rubick):
    directory = rubick / "artifact/71_performance_model/model"
    history = read_csv(directory / "profile/history.csv")
    row = next(r for r in history if r["model"] == "bert")
    params = [float(value) for key, value in row.items() if key != "model"]
    cwd = Path.cwd()
    sys.path.insert(0, str(directory))
    try:
        module = runpy.run_path(str(directory / "validate_bert.py"))
        errors = module["validate"](params, history_data=True)
    finally:
        os.chdir(cwd)
        sys.path.remove(str(directory))
    return {plan: {"relative_errors": list(map(float, values)),
                   "mean_absolute_percentage_error": 100 * sum(map(float, values)) / len(values)}
            for plan, values in errors.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubick", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rubick = args.rubick.resolve()
    out = args.out.resolve()
    if out == rubick or rubick in out.parents:
        parser.error("The output must be outside the upstream repository")
    commit = subprocess.check_output(["git", "-C", str(rubick), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        parser.error(f"Expected Rubick commit {PIN}, got {commit}")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(rubick / "sched"))
    rows, inputs, stats = inventory(rubick)
    models = {name: replay_model(name, cfg) for name in cfg["models"]}
    trace = replay_trace(cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "PROFILE_COVERAGE.csv", FIELDS, rows)
    put_json(out / "DATASET_COUNTS.json", stats)
    put_json(out / "INPUT_HASHES.json", inputs)
    put_json(out / "CPU_MODEL_PROBE.json", {
        "rubick_commit": PIN, "python": sys.version.split()[0],
        "dependencies": {p: version(p) for p in ("numpy", "scipy", "autograd", "pandas")},
        "replay": models, "trace_query": trace,
        "bert_history_validation": replay_bert_validation(rubick),
    })
    print(f"Inventory: {dict(Counter(r['evidence_kind'] for r in rows))}")
    print(f"CPU probes: {sum(len(m['resource_grid']) for m in models.values())} grid points, "
          f"{len(models)} models, {sum(m['equal_nonzero_bandwidth_pairs'] for m in models.values())} bandwidth comparisons")


if __name__ == "__main__":
    main()
