"""Inspect the pinned Arena profile before any upstream pickle load."""

from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle
import pickletools
import re


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream" / "arena"
PROFILE = UPSTREAM / "database" / "prof_database.pkl"
AUDIT = ROOT / "research" / "audit" / "arena"
PROFILE_SHA256 = "1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88"
DATA_OPCODES = {
    "PROTO", "FRAME", "STOP", "MEMOIZE", "SHORT_BINUNICODE",
    "BINFLOAT", "EMPTY_DICT", "MARK", "SETITEMS", "SETITEM",
}
DEVICE_KEY = re.compile(r"(?P<prefix>\d+)_(?P<gpu>[\w-]+)_(?P<nodes>\d+)_n_(?P<per_node>\d+)_d")


class DataOnlyUnpickler(pickle.Unpickler):
    """Reject global object resolution and references to external objects."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Global {module}.{name} is not permitted")

    def persistent_load(self, pid):
        raise pickle.UnpicklingError(f"Persistent ID {pid!r} is not permitted")


def load_verified_profile():
    blob = PROFILE.read_bytes()
    digest = sha256(blob).hexdigest()
    if digest != PROFILE_SHA256:
        raise ValueError(f"Unexpected profile SHA-256: {digest}")
    ops = list(pickletools.genops(blob))
    unexpected = {op.name for op, _, _ in ops} - DATA_OPCODES
    if unexpected or ops[-1][2] != len(blob) - 1:
        raise ValueError(f"Unexpected pickle stream: {unexpected}")
    profile = DataOnlyUnpickler(io.BytesIO(blob)).load()
    evidence = {
        "path": str(PROFILE.relative_to(ROOT).as_posix()),
        "bytes": len(blob),
        "sha256": digest,
        "pickle_protocol": ops[0][1],
        "opcodes": dict(sorted(Counter(op.name for op, _, _ in ops).items())),
    }
    return profile, evidence


def inventory(profile, evidence):
    if set(profile) != {"optimal"}:
        raise ValueError(f"Unexpected top-level sections: {list(profile)}")
    models = profile["optimal"]
    by_family, by_gpu, by_gpu_count, by_batch = Counter(), Counter(), Counter(), Counter()
    locations, sizes_by_family = set(), {}
    for model_key, devices in models.items():
        family, size, batch = model_key.rsplit("_", 2)
        sizes_by_family.setdefault(family, set()).add(size)
        for device_key, iteration_time in devices.items():
            match = DEVICE_KEY.fullmatch(device_key)
            if match is None or type(iteration_time) is not float:
                raise ValueError(f"Unexpected data under {model_key}/{device_key}")
            gpu = match["gpu"]
            nodes, per_node = int(match["nodes"]), int(match["per_node"])
            if nodes != int(match["prefix"]):
                raise ValueError(f"Inconsistent host count in {device_key}")
            locations.add((gpu, nodes, per_node))
            by_family[family] += 1
            by_gpu[gpu] += 1
            by_gpu_count[nodes * per_node] += 1
            by_batch[int(batch)] += 1
    return {
        **evidence,
        "root_type": type(profile).__name__,
        "sections": {"optimal": {
            "model_batch_key_count": len(models),
            "empty_model_batch_key_count": sum(not devices for devices in models.values()),
            "record_count": sum(by_gpu.values()),
            "leaf_type": "float",
            "leaf_quantity": "end-to-end iteration time in seconds (db_querier.py)",
        }},
        "model_family_count": len(sizes_by_family),
        "model_families": {family: sorted(sizes) for family, sizes in sorted(sizes_by_family.items())},
        "model_variant_count": sum(map(len, sizes_by_family.values())),
        "records_by_model_family": dict(sorted(by_family.items())),
        "records_by_gpu_type": dict(sorted(by_gpu.items())),
        "records_by_total_gpu_count": dict(sorted(by_gpu_count.items())),
        "records_by_global_batch_size": dict(sorted(by_batch.items())),
        "batch_sizes_in_model_keys": sorted({int(key.rsplit("_", 1)[1]) for key in models}),
        "hardware_layouts": [
            {"gpu_type": gpu, "nodes": nodes, "gpus_per_node": per_node, "total_gpus": nodes * per_node}
            for gpu, nodes, per_node in sorted(locations)
        ],
        "parallelism": {
            "named_sections": ["optimal"],
            "explicit_pp_dp_mp_tuples": 0,
            "basis": "The official querier treats these scalar leaves as optimal iteration times.",
        },
    }


if __name__ == "__main__":
    profile, evidence = load_verified_profile()
    report = inventory(profile, evidence)
    (AUDIT / "profile_inventory.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
