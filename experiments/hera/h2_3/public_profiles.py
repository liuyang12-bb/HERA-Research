"""Project every valid published Rubick CPU tier, keeping deployment UNKNOWN."""

from collections import Counter
import csv
from itertools import pairwise

from experiments.hera.h2_2.public_replay import serialize_profile
from hera.candidates import CandidateGenerator
from hera.models import EvidenceStatus
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter

from .fixtures import ROOT


MODEL = "llama7b_bsz16"


def _raw_csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {line: row for line, row in enumerate(csv.DictReader(stream), start=2)}


def _exclude(profile, raw):
    seconds = raw["iter_time_s"] or raw["iter_time_ms"]
    reasons = []
    if seconds and float(seconds) == 0:
        reasons.append("ZERO_REPORTED_TIME")
    if profile.record_status == EvidenceStatus.FAILED:
        reasons.append("FAILED_OR_INVALID")
    if profile.ambiguous_latency:
        reasons.append("AMBIGUOUS_QUERY_KEY")
    if profile.prediction.iteration_time.value is None:
        reasons.append("NO_USABLE_POSITIVE_TIME")
    if profile.gpu_count is None or profile.cpu_threads_per_gpu.value is None:
        reasons.append("MISSING_GPU_COUNT_OR_THREAD_TIER")
    return reasons


def _winner(options, thread_cap, threshold):
    eligible = [option for option in options if option.profile.cpu_threads_per_gpu.value <= thread_cap
                and option.profile.prediction.iteration_time.value <= threshold]
    return min(eligible, key=lambda item: (item.profile.gpu_count, item.profile.prediction.iteration_time.value,
                                          item.candidate_id), default=None)


def breakpoint_table(options):
    caps = sorted({option.profile.cpu_threads_per_gpu.value for option in options})
    times = sorted({option.profile.prediction.iteration_time.value for option in options})
    windows = [(None, times[0]), *pairwise(times), (times[-1], None)] if times else []
    table = []
    for cap in caps:
        for lower, upper in windows:
            winner = _winner(options, cap, lower) if lower is not None else None
            key = dict(winner.profile.source.query_key) if winner else {}
            table.append({
                "data_class": "PUBLIC_PROFILE_PROJECTION",
                "thread_cap_per_gpu": cap, "lower_threshold_seconds_inclusive": lower,
                "upper_threshold_seconds_exclusive": upper,
                "preference": "ARCHIVE_MATCH" if winner else "NO_ARCHIVE_MATCH",
                "gpu_count": winner.profile.gpu_count if winner else None,
                "threads_per_gpu": winner.profile.cpu_threads_per_gpu.value if winner else None,
                "plan": winner.profile.raw_plan if winner else None,
                "raw_placement": winner.profile.placement if winner else None,
                "seconds_per_step": winner.profile.prediction.iteration_time.value if winner else None,
                "source_line": int(key["source_line"]) if winner else None,
                "candidate_id": winner.candidate_id if winner else None,
                "deployment": "UNKNOWN" if winner else None,
            })
    return table


def public_manifest():
    rubick = RubickProfileAdapter(ROOT)
    raw = _raw_csv_rows(ROOT / rubick.path)
    eligible, excluded = [], []
    for profile in rubick.query(MODEL):
        key = dict(profile.source.query_key)
        if key["evidence_kind"] != "PUBLISHED_PROFILE":
            continue
        archived = raw[int(profile.source.locator.rsplit(":", 1)[1])]
        reasons = _exclude(profile, archived)
        if reasons:
            excluded.append({
                "source": key["source"], "source_line": int(key["source_line"]),
                "raw_gpu_count": archived["gpus"], "raw_plan": archived["plan"],
                "raw_cpu_threads_per_gpu": archived["cpu_threads_per_gpu"],
                "raw_seconds": archived["iter_time_s"], "raw_milliseconds": archived["iter_time_ms"],
                "raw_status": archived["status"], "reasons": reasons,
            })
        else:
            eligible.append(profile)
    options = CandidateGenerator.project(eligible)
    arena = ArenaProfileAdapter(ROOT)
    arena_rows = CandidateGenerator.project(arena.query("wide_resnet_1B_512", node_count=2, parallelism=(2, 2, 1)))
    sample = [serialize_profile(row) for row in arena_rows if row.profile.placement in
              {"2_a10_2_n_2_d", "2_a40_2_n_2_d", "2_a100_2_n_2_d"}
              and row.profile.prediction.iteration_time.value is not None]
    return {
        "data_class": "PUBLIC_PROFILE_PROJECTION", "scheduling_runs": 0, "model": MODEL,
        "objective": "Meet the seconds-per-step threshold and then minimize archived GPU count",
        "tie_break": "Faster observed seconds/step, then stable candidate ID",
        "source_sha256": {arena.path: arena.digest, rubick.path: rubick.digest},
        "arena_adapter": {"records": len(arena.records()), "native_parallelism_sample": sample,
                          "source_status_counts": dict(Counter(row.record_status for row in arena.records()))},
        "rubick_adapter": {"records": len(rubick.records()), "published_rows_for_model": len(eligible) + len(excluded),
                           "eligible_source_rows": len(eligible), "projected_candidates": len(options),
                           "excluded_rows": excluded, "excluded_reason_counts": dict(Counter(
                               reason for row in excluded for reason in row["reasons"]
                           )),
                           "valid_candidates": [serialize_profile(option) for option in options]},
        "breakpoints": breakpoint_table(options),
    }
