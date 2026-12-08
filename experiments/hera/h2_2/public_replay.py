"""Public archive projections. Physical scheduling stays UNKNOWN for these records."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter_ns

from hera.candidates import CandidateGenerator
from hera.models import EvidenceStatus
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter


MODELS = {
    "arena": ("wide_resnet_1B_512", "wide_resnet_2B_512", "moe_2.4B_512", "bert_760M_256"),
    "rubick": ("bert", "roberta", "vit", "llama7b_bsz16"),
}
UNKNOWN_RESOURCES = ("BOUND_PLAN_AND_PLACEMENT", "CPU_QUOTA", "HOST_RAM_PEAK", "VRAM_PEAK", "LINK_RESERVATION")
CPU_CASES = {"tight-a": 2, "tight-b": 2, "loose-a": 4, "loose-b": 4}
MODES = ("CPU-aware", "GPUOnly", "Sequential", "HeraJoint")


def serialize_profile(option):
    profile = option.profile
    return {
        "candidate_id": option.candidate_id,
        "model": profile.model,
        "gpu_sku": profile.gpu_sku,
        "gpu_count": profile.gpu_count,
        "raw_placement": profile.placement,
        "raw_plan": profile.raw_plan,
        "parallelism": profile.parallelism,
        "parallelism_kind": profile.parallelism_kind,
        "batch_samples": profile.batch_samples,
        "batch_kind": profile.batch_kind,
        "cpu_threads_per_gpu": asdict(profile.cpu_threads_per_gpu),
        "iteration_time": asdict(profile.prediction.iteration_time),
        "throughput": asdict(profile.prediction.throughput),
        "row_status": profile.record_status,
        "ambiguous_latency": profile.ambiguous_latency,
        "sources": [asdict(source) for source in option.sources],
        "deployment": "UNKNOWN",
        "unknown_resources": (*UNKNOWN_RESOURCES, *(("GPU_SKU",) if profile.gpu_sku is None else ())),
    }


def _finite_rows(rows):
    return [row for row in rows if not row.ambiguous_latency
            and row.prediction.iteration_time.value is not None and row.gpu_count is not None]


def _archive_pool(adapter, model):
    finite = _finite_rows(adapter.query(model))
    if isinstance(adapter, ArenaProfileAdapter):
        if model == MODELS["arena"][0]:
            finite = [row for row in finite if row.parallelism == (2, 2, 1)
                      and row.placement in {f"2_{sku}_2_n_2_d" for sku in ("a10", "a40", "a100")}]
    else:
        finite = [row for row in finite if dict(row.source.query_key)["evidence_kind"] == "PUBLISHED_PROFILE"]
    pool = CandidateGenerator.project(finite, top_k=12)
    if not pool:
        raise ValueError(f"No eligible public profile rows for {model}")
    return pool


def archive_replay(adapter, system, orders):
    pools = {model: _archive_pool(adapter, model) for model in MODELS[system]}
    catalogs = {name: [serialize_profile(entry) for entry in options] for name, options in pools.items()}
    reasons = Counter(reason for entries in catalogs.values() for entry in entries
                      for reason in entry["unknown_resources"])
    traces = []
    for run_id, order in enumerate(orders):
        start = perf_counter_ns()
        jobs = [{"at_seconds": index, "model": model, "status": "UNKNOWN",
                 "candidate_ids": [entry.candidate_id for entry in pools[model]]} for index, model in enumerate(order)]
        traces.append({"run_id": run_id, "arrivals": jobs, "checking_ns": perf_counter_ns() - start})
    return {
        "data_class": "PUBLIC_PROFILE_REPLAY",
        "source_csv": adapter.path,
        "source_sha256": adapter.digest,
        "all_adapter_rows": len(adapter.records()),
        "catalogs": catalogs,
        "runs": traces,
        "metrics": {"admission_rate": 0.0, "completed_jobs": 0, "unknown_rate": 1.0,
                    "mean_jct_seconds": None, "total_goodput": None, "gpu_utilization": None,
                    "cpu_utilization": None, "ram_utilization": None, "fragmentation": None,
                    "scheduling_latency_ns": None,
                    "rejection_reasons": {key: count * len(traces) for key, count in sorted(reasons.items())}},
    }


def observed_cpu_pool(adapter):
    rows = []
    for placement, plan, threads in (("1", "zero-offload+gc", 2), ("1", "zero-offload+gc", 4), ("4", "221", 2)):
        matches = _finite_rows(adapter.query("llama7b_bsz16", placement=placement, raw_plan=plan,
                                             cpu_threads_per_gpu=threads))
        if len(matches) != 1 or matches[0].prediction.iteration_time.status != EvidenceStatus.MEASURED:
            raise ValueError(f"Missing unique observed CPU point: {placement}, {plan}, {threads}")
        rows.extend(matches)
    return CandidateGenerator.project(rows)


def cpu_preference(pool, mode, thread_cap, slo_seconds):
    if mode not in MODES:
        raise ValueError(f"Unknown CPU projection mode: {mode}")
    on_time = [entry for entry in pool if entry.profile.prediction.iteration_time.value <= slo_seconds]
    filtered = []
    if mode in ("CPU-aware", "HeraJoint"):
        filtered = [{"candidate_id": entry.candidate_id, "reason": "THREAD_SETTING_ABOVE_CAP"}
                    for entry in on_time if entry.profile.cpu_threads_per_gpu.value > thread_cap]
        on_time = [entry for entry in on_time if entry.profile.cpu_threads_per_gpu.value <= thread_cap]
    ranked = sorted(
        on_time,
        key=lambda entry: (entry.profile.gpu_count, entry.profile.prediction.iteration_time.value,
                           entry.candidate_id),
    )
    attempts = filtered
    for entry in ranked:
        if mode == "GPUOnly" or entry.profile.cpu_threads_per_gpu.value <= thread_cap:
            return entry, attempts
        attempts.append({"candidate_id": entry.candidate_id, "reason": "THREAD_SETTING_ABOVE_CAP"})
    return None, attempts


def cpu_experiment(adapter, orders):
    pool = observed_cpu_pool(adapter)
    # Use the archive's observed four-thread setting as the fixed deadline.
    slo = next(entry.profile.prediction.iteration_time.value for entry in pool
               if entry.profile.gpu_count == 1 and entry.profile.cpu_threads_per_gpu.value == 4)
    traces = []
    for run_id, order in enumerate(orders):
        decisions = []
        for mode in MODES:
            for owner in order:
                started = perf_counter_ns()
                selected, rejected = cpu_preference(pool, mode, CPU_CASES[owner], slo)
                decisions.append({
                    "mode": mode, "job": owner, "cpu_threads_per_gpu_cap": CPU_CASES[owner],
                    "preference_id": selected.candidate_id if selected else None,
                    "diagnostic_seconds_per_step": selected.profile.prediction.iteration_time.value if selected else None,
                    "diagnostic_gpu_count": selected.profile.gpu_count if selected else None,
                    "rejected": rejected, "deployment": "UNKNOWN",
                    "projection_ns": perf_counter_ns() - started,
                })
        traces.append({"run_id": run_id, "arrival_order": order, "decisions": decisions})
    return {
        "data_class": "PUBLIC_PROFILE_PROJECTION",
        "source_csv": adapter.path, "source_sha256": adapter.digest,
        "objective": "min archive GPU count under a fixed observed seconds-per-step threshold",
        "thread_unit": "configured threads/GPU", "slo_seconds_per_step": slo,
        "candidates": [serialize_profile(entry) for entry in pool],
        "runs": traces,
        "metrics": {"admission_rate": 0.0, "completed_jobs": 0, "mean_jct_seconds": None,
                    "total_goodput": None, "gpu_utilization": None, "cpu_utilization": None,
                    "ram_utilization": None, "fragmentation": None, "scheduling_latency_ns": None,
                    "unknown_rate": 1.0,
                    "rejection_reasons": {key: len(traces) * len(CPU_CASES) * len(MODES)
                                          for key in (*UNKNOWN_RESOURCES, "GPU_SKU")}},
    }
