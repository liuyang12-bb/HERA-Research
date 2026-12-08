"""Print a reproducible read-only probe using the two pinned audit catalogs."""

from collections import Counter
import json
from pathlib import Path

from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter


def quantity(evidence):
    return {"status": evidence.status, "unit": evidence.unit, "value": evidence.value}


def row(profile):
    return {
        "source": {
            "system": profile.source.system, "revision": profile.source.revision,
            "locator": profile.source.locator, "query_key": dict(profile.source.query_key),
        },
        "model": profile.model,
        "gpu_sku": profile.gpu_sku,
        "gpu_count": profile.gpu_count,
        "placement": profile.placement,
        "raw_plan": profile.raw_plan,
        "parallelism": profile.parallelism,
        "parallelism_kind": profile.parallelism_kind,
        "plan_id": profile.prediction.plan_id,
        "record_status": profile.record_status,
        "iteration": quantity(profile.prediction.iteration_time),
        "throughput": quantity(profile.prediction.throughput),
        "cpu_threads_per_gpu": quantity(profile.cpu_threads_per_gpu),
        "cpu_quota": quantity(profile.cpu_requirement),
        "host_ram": quantity(profile.host_ram_requirement),
        "link_reservation": quantity(profile.bandwidth_requirement),
    }


def main():
    root = Path(__file__).resolve().parents[3]
    arena = ArenaProfileAdapter(root)
    rubick = RubickProfileAdapter(root)
    same_shape = tuple(
        profile for sku in ("a10", "a40", "a100")
        for profile in arena.query("wide_resnet_1B_512", gpu_sku=sku, gpu_count=4, node_count=2,
                                   placement=f"2_{sku}_2_n_2_d", parallelism=(2, 2, 1))
    )
    archive_options = rubick.query("llama7b_bsz16", placement="1", raw_plan="zero-offload+gc")
    output = {
        "arena": {
            "status_counts": Counter(p.record_status for p in arena.records()),
            "ambiguous_rows": sum(p.ambiguous_latency for p in arena.records()),
            "same_parallelism_different_skus": [row(p) for p in same_shape],
        },
        "rubick": {
            "status_counts": Counter(p.record_status for p in rubick.records()),
            "published_cpu_thread_options": [row(p) for p in archive_options],
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
