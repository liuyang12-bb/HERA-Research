"""Compare pinned Arena profile artifacts without running the profiler or generator."""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
import pickletools


INPUT_HASHES = {
    "database/prof_database.pkl": "1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88",
    "runtime/jaxpr/prof_log/optimal/prof_database_opt.pkl": "9483b4baa739adca9b1676af6c78482d89c67ef8f6c5bc37d7e594fdb90fbece",
    "runtime/jaxpr/prof_log/estimate_all/prof_database_est.pkl": "1ab2b4067b52f246d1afd6b9b139993e02b4bae22362244f5019429a19cd43da",
}
DATA_OPS = {
    "PROTO", "FRAME", "STOP", "MARK", "MEMOIZE", "SHORT_BINUNICODE", "BINFLOAT",
    "EMPTY_DICT", "SETITEM", "SETITEMS", "EMPTY_LIST", "APPEND", "APPENDS",
    "BININT1", "BININT", "TUPLE3", "TUPLE",
}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected class: {module}.{name}")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError(f"Unexpected persistent object: {pid}")


def load_data(arena, relative):
    data = (arena / relative).read_bytes()
    digest = sha256(data).hexdigest()
    if digest != INPUT_HASHES[relative]:
        raise ValueError(f"Profile hash mismatch: {relative} ({digest})")
    operations = list(pickletools.genops(data))
    invalid = {op.name for op, _, _ in operations} - DATA_OPS
    if invalid or operations[-1][2] != len(data) - 1:
        raise ValueError(f"Unexpected pickle contents: {relative}, {invalid}")
    return DataOnlyUnpickler(io.BytesIO(data)).load(), {
        "bytes": len(data), "sha256": digest, "opcodes": sorted({op.name for op, _, _ in operations})
    }


def normalize(raw):
    # Implements the key normalization in gen_prof_database.py::_parse_l1_key/_parse_l2_key.
    output = {}
    for model, entries in raw.items():
        fields = model.split("_")
        family_width = 2 if "wide_resnet" in model else 1
        family = "_".join(fields[:family_width])
        size, batch = fields[family_width:family_width + 2]
        key = f"{family}_{size}_{int(batch)}"
        output[key] = {}
        for device, value in entries.items():
            prefix, gpu, hosts, _, per_host, *_ = device.split("_")
            device_key = f"{prefix}_{gpu}_{int(hosts)}_n_{int(per_host)}_d"
            output[key][device_key] = value
    return output


def inspect(arena):
    loaded = [load_data(arena, path) for path in INPUT_HASHES]
    released, optimal, estimate = (data for data, _ in loaded)
    normalized = normalize(optimal)
    released_pairs = {(model, device): t for model, devices in released["optimal"].items() for device, t in devices.items()}
    estimated_pairs = {(model, device): plans for model, devices in normalize(estimate).items()
                       for device, plans in devices.items()}
    degrees, gpu_types, counts = Counter(), Counter(), Counter()
    recorded_keys, sentinel_keys = set(), set()
    sentinel_rows = 0
    for key, plans in estimated_pairs.items():
        _, device = key
        _, gpu, nodes, _, per_host, _ = device.split("_")
        for row in plans:
            if row == -1:
                sentinel_keys.add(key)
                sentinel_rows += 1
                continue
            recorded_keys.add(key)
            gpu_types[gpu] += 1
            counts[int(nodes) * int(per_host)] += 1
            degree, *latencies = row
            if len(degree) != 3 or len(latencies) != 4:
                raise ValueError(f"Unexpected estimate row: {row!r}")
            degrees["/".join(map(str, degree))] += 1
    dp = json.loads((arena / "database/dp_mem.json").read_text(encoding="utf-8"))[0]
    statuses = Counter("zero" if mem == 0 else "minus_one" if mem == -1 else "positive" if mem > 0 else "other"
                       for values in dp.values() for mem in values)
    shared = set(released_pairs) & set(estimated_pairs)
    return {
        "inputs": dict(zip(INPUT_HASHES, (meta for _, meta in loaded))),
        "published_sections": sorted(released),
        "normalized_optimal_equals_published": normalized == released["optimal"],
        "normalized_optimal_model_batch_keys": len(normalized),
        "published_device_rows": len(released_pairs),
        "estimated_model_batch_keys": len(estimate),
        "estimated_device_keys": len(estimated_pairs),
        "estimated_nonempty_device_keys": sum(bool(plans) for plans in estimated_pairs.values()),
        "estimated_device_keys_with_plan_rows": len(recorded_keys),
        "estimated_device_keys_with_sentinel_rows": len(sentinel_keys),
        "estimated_sentinel_rows": sentinel_rows,
        "estimated_plan_rows": sum(degrees.values()),
        "common_device_keys_including_empty_estimate": len(shared),
        "common_device_keys_with_estimates": len(shared & recorded_keys),
        "estimated_plan_rows_by_gpu_type": dict(sorted(gpu_types.items())),
        "estimated_plan_rows_by_gpu_count": dict(sorted(counts.items())),
        "estimated_plan_rows_by_pp_dp_mp": dict(sorted(degrees.items())),
        "dp_memory_keys": len(dp),
        "dp_memory_row_lengths": sorted({len(values) for values in dp.values()}),
        "dp_memory_value_counts": dict(sorted(statuses.items())),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arena", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.arena.resolve()), indent=2))
