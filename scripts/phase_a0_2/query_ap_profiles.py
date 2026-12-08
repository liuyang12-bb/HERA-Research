"""Read and compare public Arena AP evidence on a CPU using only the standard library."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import itertools
import json
import math
from pathlib import Path
import pickletools
import re
import runpy


BASELINE = "87b09e9109158e351803a940ef089b75d581485a"
PROF = "runtime/jaxpr/prof_log"
TUNING = "runtime/jaxpr/tuning_database/tuning_database.pkl"
TUNING_HASH = "883f023fb376a2f5654c69b63fba811f0218ef3bf5248c775354a6467d0563c2"
# Reuse A0.1's restricted unpickler and published input pin checks.
A01 = runpy.run_path(str(Path(__file__).parents[1] / "phase_a0_1" / "inspect_profiles.py"))
MODEL_KEY = re.compile(r"(bert|moe|wide_resnet)_([0-9.]+[MB])_([0-9]+)")
DEVICE_KEY = re.compile(r"([0-9]+)_([a-z0-9]+)_([0-9]+)_n_([0-9]+)_d")
SOURCE_PATHS = {
    "estimate": f"{PROF}/estimate_all/prof_database_est.pkl",
    "optimal": "database/prof_database.pkl",
}
ROW_FIELDS = (
    "source", "status", "reason", "model_key", "model", "parameter_size", "batch_size",
    "device_key", "device_prefix", "gpu_type", "nodes", "gpus_per_node", "gpu_count",
    "pp", "dp", "mp", "row_index", "sentinel", "compute_s", "intra_s", "inter_s",
    "iteration_s", "samples_per_s", "invalid_components",
)


def model_fields(key):
    name, size, batch = MODEL_KEY.fullmatch(key).groups()
    return name, size, int(batch)


def device_fields(key):
    prefix, gpu, nodes, per_node = DEVICE_KEY.fullmatch(key).groups()
    return int(prefix), gpu, int(nodes), int(per_node)


def signature(data):
    """Compare NaN fields by value class while preserving key, row and list structure."""
    if isinstance(data, dict):
        return {k: signature(v) for k, v in data.items()}
    if isinstance(data, list):
        return [signature(v) for v in data]
    if isinstance(data, tuple):
        return tuple(map(signature, data))
    if isinstance(data, float) and math.isnan(data):
        return "NaN"
    return data


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def dump_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class Profiles:
    def __init__(self, arena):
        self.arena = arena.resolve()
        self.inputs = {}
        released, upstream_optimal, estimate = [self.read(p, pin=True) for p in A01["INPUT_HASHES"]]
        self.data = {
            "estimate": estimate,
            "optimal": released["optimal"],
            "ground_truth": self.read_models(f"{PROF}/ground_truth", "*", prefix="ground_truth"),
        }
        if list(released) != ["optimal"] or A01["normalize"](upstream_optimal) != released["optimal"]:
            raise ValueError("Unexpected published optimal data")
        self.raw = {}
        for source, merged in (("estimate_all", estimate), ("optimal", upstream_optimal)):
            raw = self.read_models(f"{PROF}/{source}/raw_data", "*/*", prefix=source)
            self.raw[source] = {
                "matches_aggregate_nan_aware": signature(raw) == signature(merged),
                "files_by_directory": dict(self.file_groups),
                "models_including_empty_files": len(raw),
                "device_keys": sum(map(len, raw.values())),
            }
        fragments = self.read_models(f"{PROF}/estimate_all", "*", prefix="estimate_fragments")
        self.fragments = self.compare_fragments(fragments, estimate)
        self.tuning = self.read(TUNING)
        if self.inputs[TUNING]["sha256"] != TUNING_HASH:
            raise ValueError("Tuning database SHA-256 differs from the Arena pin")
        dp_mem = "database/dp_mem.json"
        dp_bytes = (self.arena / dp_mem).read_bytes()
        self.inputs[dp_mem] = {"sha256": sha256(dp_bytes).hexdigest(), "bytes": len(dp_bytes)}
        self.dp = json.loads(dp_bytes)[0]
        # Record the legacy DP probe without loading its NumPy object graph.
        for path in sorted((self.arena / PROF / "inspect_dp").rglob("*.pkl")):
            self.read(path.relative_to(self.arena).as_posix(), metadata_only=True)

    def read(self, relative, *, pin=False, metadata_only=False):
        if pin:
            value, metadata = A01["load_data"](self.arena, relative)
            self.inputs[relative] = metadata
            return value
        data = (self.arena / relative).read_bytes()
        operations = list(pickletools.genops(data))
        self.inputs[relative] = {"sha256": sha256(data).hexdigest(), "bytes": len(data),
                                 "opcodes": sorted({op.name for op, _, _ in operations})}
        if metadata_only:
            return None
        invalid = set(self.inputs[relative]["opcodes"]) - (A01["DATA_OPS"] | {"TUPLE2"})
        if invalid or operations[-1][2] != len(data) - 1:
            raise ValueError(f"Unsupported pickle in {relative}: {sorted(invalid)}")
        return A01["DataOnlyUnpickler"](io.BytesIO(data)).load()

    def read_models(self, subdir, glob, *, prefix):
        merged = {}
        self.file_groups = Counter()
        for path in sorted((self.arena / subdir).glob(f"{glob}.pkl")):
            if path.stem.startswith("prof_database"):
                continue
            model_fields(path.stem)
            key = path.relative_to(self.arena).as_posix()
            data = self.read(key)
            rows = merged.setdefault(path.stem, {})
            if rows.keys() & data.keys():
                raise ValueError(f"Duplicate key while merging {prefix}: {key}")
            rows.update(data)
            self.file_groups[path.parent.name] += 1
        return merged

    @staticmethod
    def compare_fragments(fragment_data, merged):
        differences = []
        shared = 0
        for model, devices in sorted(fragment_data.items()):
            for device, rows in sorted(devices.items()):
                reference = merged.get(model, {}).get(device)
                if signature(rows) == signature(reference):
                    shared += 1
                else:
                    differences.append({"model": model, "device": device, "fragment_rows": len(rows),
                                        "merged_rows": None if reference is None else len(reference)})
        return {"model_files": len(fragment_data), "matching_device_keys": shared,
                "differing_device_keys": differences}

    @staticmethod
    def output_row(source, model, device, *, status, reason, record=None, degree=None, index=None):
        family, size, batch = model_fields(model)
        prefix, gpu, nodes, per_node = device_fields(device)
        pp, dp, mp = degree if degree is not None else (None, None, None)
        gpu_count = nodes * per_node
        if degree is not None and math.prod(degree) != gpu_count:
            raise ValueError(f"Degree does not match device count: {model}, {device}, {degree}")
        row = dict.fromkeys(ROW_FIELDS)
        row.update(source=source, status=status, reason=reason, model_key=model, model=family,
                   parameter_size=size, batch_size=batch, device_key=device, device_prefix=prefix,
                   gpu_type=gpu, nodes=nodes, gpus_per_node=per_node, gpu_count=gpu_count,
                   pp=pp, dp=dp, mp=mp, row_index=index)
        if status == "FAILED":
            row["sentinel"] = repr(record)
        if status in {"EXACT", "ESTIMATED"}:
            components = ("compute_s", "intra_s", "inter_s")
            if source == "estimate":
                invalid = []
                for field, value in zip(components, record[:-1]):
                    if math.isfinite(value) and value >= 0:
                        row[field] = value
                    else:
                        invalid.append(f"{field}={value!r}")
                row["invalid_components"] = ";".join(invalid)
            row["iteration_s"] = record[-1]
            row["samples_per_s"] = batch / record[-1]
        return row

    def query(self, source, model, device, degree=None):
        if source == "optimal" and degree is not None:
            return [self.output_row(source, model, device, status="MISSING",
                                    reason="scalar_has_no_degree_identity", degree=degree)]
        devices = self.data[source].get(model, {})
        if device not in devices:
            return [self.output_row(source, model, device, status="MISSING",
                                    reason="device_key_absent", degree=degree)]
        if source == "optimal":
            records = [(None, devices[device])]
        else:
            records = devices[device]
        output = []
        failed_untagged = False
        for index, row in enumerate(records):
            tagged = isinstance(row, tuple)
            if not tagged:
                failed_untagged = True
            if degree is not None and (not tagged or row[0] != degree):
                continue
            values = row[1:] if tagged else (row,)
            valid = math.isfinite(values[-1]) and values[-1] > 0
            if valid:
                status = "ESTIMATED" if source == "estimate" else "EXACT"
                reason = {"estimate": "uniform_profiler_estimate", "ground_truth": "alpa_measured_key",
                          "optimal": "published_scalar_key"}[source]
            else:
                status = "FAILED"
                reason = "untagged_sentinel" if not tagged else "invalid_iteration"
            output.append(self.output_row(source, model, device, status=status, reason=reason,
                                          record=values if valid else values[-1],
                                          degree=row[0] if tagged else None, index=index))
        if not output:
            if not records:
                reason = "device_key_empty"
            elif failed_untagged:
                reason = "degree_unattributed_failure"
            else:
                reason = "degree_not_recorded"
            output.append(self.output_row(source, model, device, status="MISSING",
                                          reason=reason, degree=degree))
        return output


def uniform_degrees(gpu_count):
    """Mirror the power-of-two triple enumeration in crius_uniform_profile.py."""
    if gpu_count <= 0 or gpu_count & (gpu_count - 1):
        raise ValueError(f"Expected a power-of-two GPU count, found {gpu_count}")
    log_count = gpu_count.bit_length() - 1
    return [(2**p, 2**d, 2**(log_count - p - d))
            for p in range(log_count + 1) for d in range(log_count - p + 1)]


def build_coverage(profiles):
    """Declare the denominator as observed estimate device keys x observed model/batch keys."""
    rows = []
    devices = sorted({key for entries in profiles.data["estimate"].values() for key in entries})
    for model, device in itertools.product(sorted(profiles.data["estimate"]), devices):
        observed = profiles.query("estimate", model, device)
        rows.extend(observed)
        if device not in profiles.data["estimate"][model]:
            continue
        _, _, nodes, per_node = device_fields(device)
        recorded = {(r["pp"], r["dp"], r["mp"]) for r in observed if r["pp"] is not None}
        for degree in uniform_degrees(nodes * per_node):
            if degree not in recorded:
                rows.extend(profiles.query("estimate", model, device, degree))
    for source in ("optimal", "ground_truth"):
        for model, entries in sorted(profiles.data[source].items()):
            for device in sorted(entries):
                rows.extend(profiles.query(source, model, device))
    return rows


def describe(profiles, coverage):
    dimensions = ("model", "parameter_size", "batch_size", "gpu_type", "nodes", "gpus_per_node", "gpu_count")
    estimate = [r for r in coverage if r["source"] == "estimate" and r["status"] == "ESTIMATED"]
    by_degree = Counter(f'{r["pp"]}/{r["dp"]}/{r["mp"]}' for r in estimate)
    groups = defaultdict(list)
    for row in estimate:
        groups[tuple(row[k] for k in ("model_key", "device_key", "pp", "dp", "mp"))].append(row)
    repeats = [values for values in groups.values() if len(values) > 1]
    conflicts = [values for values in repeats if len({r["iteration_s"] for r in values}) > 1]
    failed = [r for r in coverage if r["source"] == "estimate" and r["status"] == "FAILED"]
    by_model = Counter(k[0] for k in groups)
    model_sizes = defaultdict(set)
    for model in by_model:
        family, size, _ = model_fields(model)
        model_sizes[family].add(size)
    data_keys = {source: {(m, d) for m, devices in table.items() for d in devices}
                 for source, table in profiles.data.items()}
    estimate_shapes = {d for _, d in data_keys["estimate"]}
    print(f"Estimated rows {len(estimate)}, distinct degree keys {len(groups)}, "
          f"repeated keys {len(repeats)}, conflicting iteration keys {len(conflicts)}")
    return {
        "arena_commit": BASELINE,
        "sources": {
            source: {"model_batch_keys": len(table), "device_keys": len(data_keys[source]),
                     "empty_device_keys": sum(not r for ds in table.values() for r in ds.values()),
                     "status_counts": dict(Counter(row["status"] for row in coverage if row["source"] == source))}
            for source, table in profiles.data.items()
        },
        "estimate_dimensions_positive_rows": {k: dict(Counter(r[k] for r in estimate)) for k in dimensions},
        "estimate_status_reasons": dict(Counter(r["reason"] for r in coverage if r["source"] == "estimate")),
        "estimate_device_keys": sorted(estimate_shapes),
        "estimate_missing_denominator_device_keys": len(profiles.data["estimate"]) * len(estimate_shapes),
        "estimate_positive_coverage_device_keys": len({k[:2] for k in groups}),
        "estimate_positive_degree_rows": dict(by_degree),
        "estimate_distinct_degree_keys": len(groups),
        "estimate_repeated_degree_keys": len(repeats),
        "estimate_conflicting_e2e_degree_keys": len(conflicts),
        "estimate_invalid_component_patterns": dict(Counter(r["invalid_components"] or "all_finite_nonnegative" for r in estimate)),
        "estimate_by_model_distinct_degree_keys": dict(by_model),
        "estimate_failure_sentinels": dict(Counter(r["sentinel"] for r in failed)),
        "estimate_failure_device_keys": dict(Counter(r["device_key"] for r in failed)),
        "estimate_model_sizes": {k: sorted(v) for k, v in model_sizes.items()},
        "estimate_models_all": sorted(profiles.data["estimate"]),
        "optimal_models_all": sorted(profiles.data["optimal"]),
        "optimal_estimate_shared_device_keys": len(data_keys["optimal"] & data_keys["estimate"]),
        "optimal_estimate_shared_device_keys_with_positive_estimates": len(
            data_keys["optimal"] & {k[:2] for k in groups}),
        "raw_merge_comparison": profiles.raw,
        "estimate_fragments": profiles.fragments,
        "tuning_plan_sets": {k: len(v) for k, v in profiles.tuning["plan_set"].items()},
        "tuning_selected_cell_num_stages": profiles.tuning["selected_cell_num_stages"],
        "dp_mem_values": dict(Counter("positive" if x > 0 else str(x)
                                      for seq in profiles.dp.values() for x in seq)),
    }


def select_models(summary, limit):
    """Take the most covered batch from each distinct family/size, breaking ties by key."""
    counts = summary["estimate_by_model_distinct_degree_keys"]
    chosen = {}
    for key in sorted(counts, key=lambda key: (-counts[key], key)):
        chosen.setdefault(model_fields(key)[:2], key)
    return list(chosen.values())[:limit]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arena, out = args.arena.resolve(), args.out.resolve()
    if out == arena or arena in out.parents:
        parser.error("Output must be outside the upstream checkout")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    profiles = Profiles(arena)
    coverage = build_coverage(profiles)
    summary = describe(profiles, coverage)
    selected = select_models(summary, config["max_distinct_model_sizes"])
    sample = [r for r in coverage if r["source"] == "estimate" and r["model_key"] in selected]
    groups = defaultdict(list)
    for r in sample:
        if r["status"] == "ESTIMATED":
            groups[tuple(r[k] for k in ("model_key", "device_key", "pp", "dp", "mp"))].append(r)
    candidates = []
    conflicts = []
    for rows in groups.values():
        if len({r["iteration_s"] for r in rows}) == 1:
            candidates.append(rows[0])
        else:
            conflicts.extend(rows)
    explicit = []
    explicit_keys = ("source", "model", "device")
    for query in config["queries"]:
        degree = None if query.get("degree") is None else tuple(query["degree"])
        result = profiles.query(*(query[k] for k in explicit_keys), degree)
        statuses = sorted({r["status"] for r in result})
        if statuses != query["expect"]:
            raise ValueError(f"Unexpected query status {statuses}: {query}")
        explicit.append({"query": query, "results": result})
    dump = {
        "selected_models": selected, "candidate_count": len(candidates),
        "selected_conflicting_degree_keys": len({tuple(r[k] for k in ("model_key", "device_key", "pp", "dp", "mp"))
                                                for r in conflicts}),
        "selected_conflicting_degree_records": conflicts, "explicit_queries": explicit,
        "best_estimated_candidate_in_each_shape": [
            min(rows, key=lambda row: row["iteration_s"])
            for _, g in itertools.groupby(candidates, key=lambda r: (r["model_key"], r["device_key"]))
            if (rows := list(g))
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    dump_csv(out / "AP_PROFILE_COVERAGE.csv", ROW_FIELDS, coverage)
    dump_csv(out / "AP_CANDIDATES.csv", ROW_FIELDS, candidates)
    dump_json(out / "AP_PROFILE_COUNTS.json", summary)
    dump_json(out / "AP_QUERY_RESULTS.json", dump)
    dump_json(out / "AP_INPUT_HASHES.json", profiles.inputs)
    print(f"Selected {selected}; {len(candidates)} unambiguous candidate rows; "
          f"{len(conflicts)} conflicting records retained; {len(explicit)} assertions passed")


if __name__ == "__main__":
    main()
