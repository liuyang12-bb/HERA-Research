"""Validate raw measurements and aggregate exact H3.5 GPU training identities."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean, median

from jsonschema import Draft202012Validator

from experiments.hera.h2_5.collect import write_json
from experiments.hera.h3_5.collect import shared_overlap
from experiments.hera.h3_5.environment import FROZEN, MIB, load
from hera.models.workload import identity


ROOT = FROZEN.parents[3]
SCHEMA = Path(__file__).with_name("observation.schema.json")
PHASES = ("initialization_start", "warmup_start", "ready", "steady_start", "steady_end", "exit")
WORK = ("model", "global_batch", "microbatch", "accumulation", "precision", "optimizer", "workers",
        "pin_memory", "deterministic_cudnn", "cublas_workspace_config")
DATA = ("dataset", "split", "rows", "member", "archive_md5", "archive_sha256", "content_sha256")
SEQUENCE = ("initial_state_sha256", "first_global_batch_sha256", "ordered_samples")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def binding(row):
    subset = {key: row["dataset"][key] for key in DATA}
    work_id = identity("h35-workload", 1, canonical(row["workload"]), canonical(subset),
                       row["collector_files"]["experiments/hera/h2_5/workloads.py"],
                       row["collector_files"]["experiments/hera/h2_6/worker.py"])
    device, control = row["device"], row["control"]
    gpu_id = identity("h35-gpu-configuration", 1, device["sku"], device["vram_capacity_bytes"], device["count"])
    plan = identity("h35-measured-plan", 1, work_id, gpu_id, row["plan_name"], device["allocator_limit_bytes"],
                    canonical(control), canonical(row["runtime"]), row["config_sha256"])
    placement = identity("h35-placement", 1, row["host_label"], gpu_id, device["uuid"], device["pci_bus_id"],
                         device["driver"], tuple(control["affinity"]), row["scope"], canonical(control["parent"]))
    return {"workload_id": work_id, "plan_id": plan, "gpu_configuration_id": gpu_id, "placement_id": placement,
            "repeat_id": identity("h35-repeat", 1, row["group_id"], row["worker_id"], row["seed"], placement)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_worker(row, config, *, config_hash, collector_files, dataset):
    Draft202012Validator(load(SCHEMA)).validate(row)
    require(row["config_sha256"]==config_hash and row["collector_files"]==collector_files,
            "Worker is outside this frozen source binding")
    require(all(row["dataset"].get(k)==dataset[k] for k in DATA), "CIFAR member or provenance does not match")
    require(all(row["workload"][k]==config[k] for k in WORK), "Frozen workload mismatch")
    require(all(row["runtime"][k]==config[k] for k in ("torch", "torchvision", "cuda", "numpy", "pillow")), "Runtime lock mismatch")
    require(0 <= row["repeat"] < len(config["seeds"]) and row["seed"]==config["seeds"][row["repeat"]],
            "Unregistered repeat or seed")

    control, dev = row["control"], row["device"]
    parent = control["parent"]
    bp = config["windows_control"]["plans"][row["plan_name"]]["relative_child_basis_points"]
    system = bp*parent["readback_bp"]//10000 if parent["basis"]=="SYSTEM" else None
    require(control["child_requested_bp"]==control["child_readback_bp"]==bp and control["effective_system_bp"]==system
            and len(control["affinity"])==config["logical_cpu_count"]
            and control["child_commit_limit_bytes"]==config["memory_guard"]["child_commit_mib"]*MIB
            and parent["requested_bp"]==parent["readback_bp"]==config["windows_control"]["parent_basis_points"]
            and parent["commit_limit_bytes"]==config["memory_guard"]["parent_commit_mib"]*MIB
            and parent["basis"]==("AMBIENT_JOB_CHAIN" if parent["ambient_job_before_attach"] else "SYSTEM"),
            "Native parent or child control/readback mismatch")
    require(dev["uuid"]==dev["cuda_visible_devices"] and dev["count"]==1
            and dev["allocator_limit_bytes"]==config["allocator_guard_mib"]*MIB, "GPU and allocator binding changed")
    require(len(row["warmup"])==config["warmup_steps"] and len(row["steps"])==config["steady_steps"]
            and row["semantics"]["ordered_samples"]==(config["warmup_steps"]+config["steady_steps"])*config["global_batch"],
            "Incomplete fixed optimizer work")
    clock = [row["phases"][key]["monotonic_ns"] for key in PHASES]
    wall = (clock[4]-clock[3])/1e9
    require(all(a<b for a,b in zip(clock,clock[1:])) and isclose(wall, row["steady_wall_s"], rel_tol=1e-9)
            and sum(s["step_seconds"] for s in row["steps"])<=wall+1e-9
            and all(isfinite(s["loss"]) and isfinite(s["step_seconds"]) for s in row["steps"]),
            "Invalid phase or synchronized optimizer timing")
    delta = row["cpu"]["job_after"]["cpu_seconds"]-row["cpu"]["job_before"]["cpu_seconds"]
    require(delta >= 0 and isclose(delta, row["cpu"]["tree_cpu_seconds"], rel_tol=1e-9)
            and isclose(delta/wall, row["cpu"]["cpu_seconds_per_wall_second"], rel_tol=1e-9), "Native CPU accounting mismatch")
    return binding(row)


def validate_group(group, config, **source):
    require(group["status"]=="COMPLETE" and group["source_class"]=="MEASURED_TRAINING", "Not an eligible completed GPU group")
    scope, workers = group["scope"], group["workers"]
    require(scope in ("SOLO", "DUAL_DISTINCT_GPU") and len(workers)==(1 if scope=="SOLO" else 2),
            "Measurement scope and worker count do not match")
    require(len({w["worker_id"] for w in workers})==len(workers), "Duplicate worker identity")
    for row in workers:
        require(all(row[k]==group[k] for k in ("group_id","scope","repeat","seed"))
                and row["control"]["parent"]==group["parent_control"]
                and row["phases"]["steady_start"]["monotonic_ns"]>=group["barrier_release"]["monotonic_ns"],
                "Worker is outside the synchronized parent group")
    if scope=="DUAL_DISTINCT_GPU":
        a,b = (w["device"] for w in workers)
        require(a["uuid"]!=b["uuid"] and a["pci_bus_id"]!=b["pci_bus_id"]
                and all(a[k]==b[k] for k in ("sku", "driver", "vram_capacity_bytes"))
                and all(w["plan_name"]=="cpu-lean" for w in workers), "Pair needs two comparable physical GPUs")
        require(group["condition"]=="cpu-lean-pair", "Wrong paired acquisition condition")
        observed = shared_overlap(workers)
        require(observed==group["overlap"] and observed["overlap_s"]>0, "GPU steady windows did not overlap")
    else:
        require(group["overlap"] is None and group["condition"]==f"{workers[0]['plan_name']}-solo",
                "Solo condition or overlap is inconsistent")
    return [validate_worker(row, config, **source) for row in workers]


def stats(values):
    seq = sorted(x for x in values if x is not None)
    return {"n": len(seq), "mean": mean(seq) if seq else None,
            "median": median(seq) if seq else None, "p95": seq[ceil(.95*len(seq))-1] if seq else None,
            "min": seq[0] if seq else None, "max": seq[-1] if seq else None}


def maximum(rows, key):
    return max((x[key] for x in rows if x[key] is not None), default=None)


def measure(row):
    steps, host = row["steps"], row["samples"]
    return {"steady_wall_s": row["steady_wall_s"], "step_s": row["steady_wall_s"]/len(steps),
            "step_p50_s": median(w["step_seconds"] for w in steps), "step_p95_s": stats(w["step_seconds"] for w in steps)["p95"],
            "loader_wait_s": mean(w["loader_wait_seconds"] for w in steps),
            "gpu_event_s": mean(w["gpu_training_seconds"] for w in steps), "cpu_tree_seconds": row["cpu"]["tree_cpu_seconds"],
            "cpu_seconds_per_wall_second": row["cpu"]["cpu_seconds_per_wall_second"],
            "trainer_rss_peak_bytes": maximum(host, "trainer_rss_bytes"),
            "child_rss_peak_bytes": maximum(host, "child_rss_bytes"), "tree_rss_peak_bytes": maximum(host, "process_tree_rss_bytes"),
            "job_commit_peak_bytes": row["ram"]["job_commit_peak_bytes"],
            "minimum_system_available_bytes": min(s["available_bytes"] for s in host),
            "gpu_allocated_peak_bytes": row["gpu"]["allocated_peak_bytes"],
            "gpu_reserved_peak_bytes": row["gpu"]["reserved_peak_bytes"],
            "gpu_busy_pct": stats(s["device_gpu_busy_percent"] for s in host)["mean"]}



def compare_semantics(normal, other):
    require(all(normal[k]==other[k] for k in ("workload", "dataset", "runtime", "host_label", "seed", "repeat"))
            and all(normal["control"][k]==other["control"][k] for k in ("parent", "affinity"))
            and all(normal["semantics"][k]==other["semantics"][k] for k in SEQUENCE),
            "Reference, workload or training semantics do not match")
    require(all(normal["device"][k]==other["device"][k] for k in ("sku", "vram_capacity_bytes")),
            "Reference GPU is not comparable")


def import_directory(raw, config, source):
    records, solos = defaultdict(list), defaultdict(dict)
    pairs, outcomes, seen = [], [], set()
    for file in sorted(raw.glob("*.json")):
        group = load(file)
        outcomes.append({"group_id": group["group_id"], "status": group["status"], "file": file.name,
                         "parent_job_commit_peak_bytes": group.get("parent_job_commit_peak_bytes"),
                         "error": group.get("error")})
        if group["status"]!="COMPLETE":
            continue
        hashed = sha256(file.read_bytes()).hexdigest()
        ids = validate_group(group, config, **source)
        for row, bind in zip(group["workers"], ids, strict=True):
            rep = bind["repeat_id"]
            require(rep not in seen, "Duplicate repeat evidence")
            seen.add(rep)
            key = tuple(bind[k] for k in ("workload_id", "plan_id", "gpu_configuration_id", "placement_id"))
            records[key].append((row, bind, hashed, file.name))
            if row["scope"]=="SOLO":
                require(row["plan_name"] not in solos[row["repeat"]], "Ambiguous solo repeat")
                solos[row["repeat"]][row["plan_name"]] = row
        if group["scope"]=="DUAL_DISTINCT_GPU":
            pairs.append(group)
    alpha_solo, alpha_pair, semantics = [], [], []
    for repeat, members in sorted(solos.items()):
        if set(members)!={"normal", "cpu-lean"}:
            continue
        normal, lean = members["normal"], members["cpu-lean"]
        compare_semantics(normal, lean)
        require(normal["device"]["uuid"]==lean["device"]["uuid"], "Solo repeats measured on different GPUs")
        semantics.append({"repeat": repeat, "same_samples_and_initial_weights": True,
                          "warmup_loss_abs_differences": [abs(x["loss"]-y["loss"]) for x,y in zip(normal["warmup"],lean["warmup"],strict=True)],
                          "max_steady_loss_abs_difference": max(abs(x["loss"]-y["loss"])
                                                             for x,y in zip(normal["steps"],lean["steps"],strict=True))})
        alpha_solo.append({"repeat": repeat, "normal_s": normal["steady_wall_s"], "lean_s": lean["steady_wall_s"],
                           "ratio": lean["steady_wall_s"]/normal["steady_wall_s"]})
    for group in pairs:
        normal = solos.get(group["repeat"], {}).get("normal")
        require(normal is not None, "No comparable normal solo reference")
        for worker in group["workers"]:
            compare_semantics(normal, worker)
        alpha_pair.append({"repeat": group["repeat"], "normal_s": normal["steady_wall_s"],
                           "per_worker_ratio": [w["steady_wall_s"]/normal["steady_wall_s"] for w in group["workers"]],
                           "gpu_uuids": [w["device"]["uuid"] for w in group["workers"]],
                           "scope": group["scope"], **group["overlap"]})
    result = []
    for rows in records.values():
        model, keys, _, _ = rows[0]
        measures = [measure(w) for w, _, _, _ in rows]
        result.append({"binding": {k:v for k,v in keys.items() if k!="repeat_id"},
                       "scope": model["scope"], "plan_name": model["plan_name"], "runtime": model["runtime"],
                       "device": {k: model["device"][k] for k in ("sku","uuid","pci_bus_id","count","vram_capacity_bytes")},
                       "workload": model["workload"], "dataset": model["dataset"], "control": model["control"],
                       "host_label": model["host_label"], "stats": {k:stats(m[k] for m in measures) for k in measures[0]},
                       "source_class": "MEASURED_TRAINING", "replicates": [
                           {"repeat_id": x["repeat_id"], "source_file": file, "source_sha256": digest, "worker": r["worker_id"]}
                           for r,x,digest,file in rows],
                       "certified_upper_bounds": {"cpu_millicores": None, "host_ram_bytes": None, "vram_bytes": None},
                       "simulation_reservation": None})
    return {"schema_version": 1, "source_scope": "H3.5 raw observations with validated exact provenance",
            "outcomes": outcomes, "profiles": result, "semantic_checks": semantics,
            "alpha_solo": alpha_solo or None, "alpha_solo_median": median(a["ratio"] for a in alpha_solo) if alpha_solo else None,
            "alpha_pair": alpha_pair or None,
            "alpha_pair_missing_reason": None if alpha_pair else "No matched measurement on two independent physical GPUs",
            "unknown": ["deployment resource bounds", "NUMA", "total pinned memory", "Windows throttling",
                        "per-process GPU device VRAM under WDDM"]}


def source_config():
    config = load(FROZEN)
    names = ("experiments/hera/h3_5/collect.py", "experiments/hera/h3_5/worker.py",
             "experiments/hera/h3_5/environment.py", "experiments/hera/h2_6/worker.py", "experiments/hera/h2_5/workloads.py")
    return config, {"config_hash": sha256(FROZEN.read_bytes()).hexdigest(),
                    "collector_files": {k: sha256((ROOT/k).read_bytes()).hexdigest() for k in names},
                    "dataset": load(ROOT/config["dataset_manifest"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config, source = source_config()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, import_directory(args.raw, config, source))


if __name__ == "__main__":
    main()
