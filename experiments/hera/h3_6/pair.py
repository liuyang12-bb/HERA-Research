"""Measure normal and lean pairs on distinct comparable GPU devices."""
import argparse
from pathlib import Path
import sys

from jsonschema import ValidationError

from experiments.hera.h3_3.run import read, write
from experiments.hera.h3_5.collect import isolated, shared_overlap
from experiments.hera.h3_5.environment import FROZEN as TRAINING_CONFIG, MIB, inventory
from experiments.hera.h3_5.profiles import DATA, compare_semantics, require, source_config, validate_worker
from experiments.hera.h3_6.profiles import FROZEN, PLANS, digest
from experiments.hera.h3_6.run import write_checksums


DEVICE_FIELDS = ("sku", "driver", "vram_capacity_bytes")


def comparable_pair(devices, allocator_mib):
    eligible = [d for d in devices if d["uuid"] and d["pci_bus_id"]
                and d["vram_free_bytes_before_context"] >= allocator_mib * MIB]
    for index, a in enumerate(eligible):
        for b in eligible[index + 1:]:
            if (a["uuid"] != b["uuid"] and a["pci_bus_id"] != b["pci_bus_id"]
                    and all(a[key] == b[key] for key in DEVICE_FIELDS)):
                return a, b
    return ()


def group_plan(design, devices, repeats):
    if not devices:
        return []
    if len(devices) != 2 or repeats != len(design["seeds"]):
        raise ValueError("Pair collection needs two devices and the frozen seeds")
    groups = []
    for repeat, seed in enumerate(design["seeds"]):
        # Matched references on both physical GPUs, separately, before the same-repeat pairs.
        order = tuple(reversed(PLANS)) if repeat % 2 else PLANS
        for scope in ("SOLO", "DUAL_DISTINCT_GPU"):
            for plan in order:
                members = [(device,) for device in devices] if scope == "SOLO" else [devices]
                condition = f"{plan}-{'solo' if scope == 'SOLO' else 'pair'}"
                for slot, binding in enumerate(members):
                    workers = [{"worker_id": f"w{i}", "plan_name": plan, "device": device}
                               for i, device in enumerate(binding)]
                    groups.append({"group_id": f"h36-{condition}-r{repeat}-b{slot}", "scope": scope,
                                   "condition": condition, "repeat": repeat, "seed": seed, "workers": workers})
    return groups


def coverage(workers, rule):
    overlap = shared_overlap(workers)
    durations = [(w["phases"]["steady_end"]["monotonic_ns"]
                  - w["phases"]["steady_start"]["monotonic_ns"]) / 1e9 for w in workers]
    shorter = min(durations)
    require(shorter > 0., "Measurement contains an empty steady interval")
    fraction = overlap["overlap_s"] / shorter
    return {**overlap, "fraction_of_shorter_steady_interval": fraction,
            "coverage_pass": (fraction >= rule["minimum_fraction_of_shorter_steady_interval"]
                              and overlap["start_skew_s"] <= rule["maximum_steady_start_skew_s"])}


def assess(result, group, design, sources, rule, references):
    if result["status"] != "COMPLETE":
        return {"status": result["status"], "error": result.get("error"), "workers": []}
    require(result["source_class"] == "MEASURED_TRAINING" and len(result["workers"]) == len(group["workers"]),
            "Acquired worker count or source class differs from the frozen group")
    measured = []
    for worker, planned in zip(result["workers"], group["workers"], strict=True):
        require(all(worker[key] == group[key] for key in ("group_id", "scope", "repeat", "seed"))
                and worker["plan_name"] == planned["plan_name"] and worker["worker_id"] == planned["worker_id"]
                and worker["control"]["parent"] == result["parent_control"]
                and worker["phases"]["steady_start"]["monotonic_ns"] >= result["barrier_release"]["monotonic_ns"],
                "Worker was not measured under the frozen bindings and shared barrier")
        device = worker["device"]
        require(all(device[key] == planned["device"][key] for key in ("uuid", "pci_bus_id", *DEVICE_FIELDS)),
                "Measured device differs from the physical inventory")
        ids = validate_worker(worker, design, **sources)
        ref = (worker["plan_name"], group["repeat"], device["uuid"])
        row = {"binding": ids, "plan": worker["plan_name"], "gpu_uuid": device["uuid"],
               "steady_wall_s": worker["steady_wall_s"]}
        if group["scope"] == "SOLO":
            references[ref] = worker
        elif ref in references:
            solo = references[ref]
            compare_semantics(solo, worker)
            row.update(same_plan_solo_s=solo["steady_wall_s"],
                       same_plan_ratio=row["steady_wall_s"] / solo["steady_wall_s"])
            normal_ref = references.get(("normal", group["repeat"], device["uuid"]))
            if normal_ref is not None:
                compare_semantics(normal_ref, worker)
                row.update(normal_solo_s=normal_ref["steady_wall_s"],
                           ratio_to_same_gpu_normal_solo=row["steady_wall_s"] / normal_ref["steady_wall_s"])
        measured.append(row)
    pair = len(measured) == 2
    decision = coverage(result["workers"], rule) if pair else None
    if pair:
        require(len({w["gpu_uuid"] for w in measured}) == 2, "Pair reused a physical device")
    complete = not pair or (decision["coverage_pass"] and
                            all("ratio_to_same_gpu_normal_solo" in w and "same_plan_ratio" in w for w in measured))
    return {"status": "COMPARABLE" if complete else "MEASURED_BUT_OUTSIDE_COMPARISON",
            "coverage": decision, "workers": measured, "parent_control": result["parent_control"],
            "parent_job_commit_peak_bytes": result["parent_job_commit_peak_bytes"],
            "parent_cpu_seconds_after_barrier_until_exit": result["parent_cpu_seconds_after_barrier_until_exit"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "pair_status.json").exists():
        parser.error("Choose a new output directory to preserve the prior probe/collection")
    rule = read(FROZEN)["pair_coverage"]
    design = read(TRAINING_CONFIG)
    env = inventory()
    devices = comparable_pair(env["gpu_inventory"]["devices"], design["allocator_guard_mib"])
    groups = group_plan(design, devices, rule["repeats"])
    status = {"environment": env, "coverage_rule": rule, "planned_groups": groups,
              "h3_5_training_config_sha256": digest(TRAINING_CONFIG), "h3_6_pair_entry_sha256": digest(Path(__file__)),
              "pair_measurements": None, "alpha_pair": None}
    if not devices:
        status["status"] = "UNKNOWN_NO_TWO_COMPARABLE_PHYSICAL_GPUS"
    elif not args.collect:
        status["status"] = "TWO_DEVICES_ELIGIBLE_COLLECTION_NOT_REQUESTED"
    elif sys.platform != "win32" or args.data is None:
        parser.error("Collection requires the existing Windows Job runtime and --data")
    else:
        env = inventory(args.data, cuda_check=True)
        status["environment"] = env
        for key in ("torch", "torchvision", "numpy", "Pillow"):
            if env["packages"][key] != design[key.lower()]:
                parser.error(f"Existing training environment differs from the H3.5 lock: {key}")
        cuda = env["cuda_runtime"] or {}
        if not cuda.get("usable") or cuda.get("device_count", 0) < 2:
            status["status"] = "UNKNOWN_CUDA_CANNOT_ADDRESS_TWO_GPUS"
        elif env["available_ram_bytes"] < design["memory_guard"]["before_pair_mib"] * MIB:
            status["status"] = "UNKNOWN_HOST_MEMORY_GUARD"
        else:
            _, sources = source_config()
            if any(env["dataset"][key] != sources["dataset"][key] for key in DATA):
                parser.error("The available CIFAR data differs from the H3.5 frozen input")
            common = {"design": design, "data": str(args.data.resolve()), "dataset": env["dataset"],
                      "host_label": "h36-matched-physical-pair", "config_sha256": sources["config_hash"],
                      "collector_files": sources["collector_files"]}
            raw = args.out / "raw_pairs"
            raw.mkdir()
            analyses, references = {}, {}
            for group in groups:
                result = isolated({**common, "group": group}, args.scratch)
                path = raw / f"{group['group_id']}.json"
                write(path, result)
                try:
                    row = assess(result, group, design, sources, rule, references)
                except (ValueError, ValidationError) as error:
                    row = {"status": "VALIDATION_FAILED", "error": str(error)}
                analyses[group["group_id"]] = {**row, "raw": f"raw_pairs/{path.name}", "raw_sha256": digest(path)}
            accepted = {key: row for key, row in analyses.items()
                        if "-pair-" in key and row["status"] == "COMPARABLE"}
            status.update(status="MEASURED_TRAINING_ATTEMPTS", outcomes=analyses, pair_measurements=accepted or None,
                          alpha_pair={k: [w["ratio_to_same_gpu_normal_solo"] for w in v["workers"]]
                                      for k, v in accepted.items() if "cpu-lean-pair" in k} or None)
    write(args.out / "pair_status.json", status)
    write_checksums(args.out)
    print(status["status"])


if __name__ == "__main__":
    main()
