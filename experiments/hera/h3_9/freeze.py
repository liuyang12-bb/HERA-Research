"""Freeze profile rows and 24-or-fewer replay identities before scheduling."""
import argparse
import csv
from hashlib import sha256
from math import isfinite
from pathlib import Path
from random import Random
import subprocess

from experiments.hera.h3_1.profiles import scalar_database
from hera_sim.config import read, write

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
DESIGN = HERE / "design.json"
DATABASE = "upstream/arena/database/prof_database.pkl"
GIB = 2**30


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load_arena(cfg):
    rows = scalar_database(ROOT / DATABASE)["optimal"]
    points = {}
    for label, m in cfg["models"].items():
        name = f"{m['model']}_{m['variant']}_{m['batch']}"
        for sku in ("a100", "v100"):
            path = ROOT / "upstream/arena/runtime/jaxpr/prof_log/optimal/raw_data" / sku / f"{name}.pkl"
            raw = scalar_database(path)
            for count in (1, 2):
                key = f"1_{sku}_1_n_{count}_d"
                time = rows[name][key]
                if not isfinite(time) or time <= 0 or time != raw[key]:
                    raise ValueError(f"Public raw and merged scalar differ at {name}/{key}")
                points[label, sku, count] = {
                    "workload": name, "model": m["model"], "sku": sku, "gpu_count": count, "batch": m["batch"],
                    "parallelism": None, "step_time_s": time, "throughput_samples_s": m["batch"] / time,
                    "cpu_m": None, "host_ram_bytes": None, "vram_bytes_per_gpu": None,
                    "source_commit": cfg["upstream"]["arena"],
                    "source_key": f"optimal/{name}/{key}", "raw_path": relative(path),
                    "raw_sha256": digest(path), "evidence_type": "PUBLIC_MEASURED",
                    "scope": "Published Arena scalar measurement, matching same-SKU raw artifact; exact AP recipe unavailable",
                }
    return points


def source_dossiers(cfg):
    """Record incompatible historical and upstream readings without joining time series."""
    measured = ROOT / "research/implementation/hera/h3_7/results/source_profiles.json"
    groups = read(measured)
    history = [
        "experiments/hera/h2_6/results/A/calibration.jsonl.gz",
        "research/implementation/hera/h3_4/results/theory_and_gate_witnesses.json",
        "research/implementation/hera/h3_5/results/profiles.json",
        "research/implementation/hera/h3_6/results/effective_config.json",
        "research/implementation/hera/h3_7/results/source_profiles.json",
        "experiments/hera/h3_8/inputs/manifest.json",
    ]
    hashes = {name: digest(ROOT / name) for name in history}
    rubick = ROOT / "upstream/rubick/simulator/traces/bert/placements.csv"
    sia = ROOT / "upstream/sia/sia-simulator/traces/cifar10/placements-azure.csv"
    prediction = ROOT / "research/audit/rubick/CPU_MODEL_PROBE.json"
    with rubick.open(newline="", encoding="utf-8") as f:
        rubick_row = next(csv.DictReader(f))
    with sia.open(newline="", encoding="utf-8") as f:
        sia_row = next(csv.DictReader(f))
    synergy = HERE / "sources/synergy_bert_sample.json"
    return {
        "historical_sha256": hashes,
        "MEASURED": {label: {
            "ratio": g["alpha_cpu"], "normal_binding": g["plans"]["normal"]["binding"],
            "lean_binding": g["plans"]["cpu-lean"]["binding"],
            "sku": g["plans"]["normal"]["device"]["sku"],
            "role": "qualitative source of heterogeneous sensitivity; no A100/V100 transfer",
        } for label, g in groups.items()},
        "rubick": {"commit": cfg["upstream"]["rubick"], "file": relative(rubick), "sha256": digest(rubick),
                   "row_line": 2, "row": rubick_row, "evidence_type": "PUBLIC_MEASURED",
                   "usage": "Audit only; batch and exact GPU SKU unbound in this BERT CSV row."},
        "sia": {"commit": cfg["upstream"]["sia"], "file": relative(sia), "sha256": digest(sia), "row_line": 2,
                "row": sia_row, "evidence_type": "PUBLIC_MEASURED",
                "usage": "Audit only; CIFAR-10 local-batch latency/sync, not equivalent BERT/MoE/Wide ResNet optimizer steps."},
        "synergy": read(synergy) | {"frozen_excerpt_sha256": digest(synergy)},
        "MODEL_PREDICTED": {"file": relative(prediction), "sha256": digest(prediction),
                            "usage": "Audit only; Rubick fitted queries retain model-specific input and scope."},
    }


def offer(m, sku, point, label, group, totals, multiplier=1.):
    count = point["gpu_count"]
    cpu, ram = totals
    binding = point["source_key"]
    return {"name": label, "groups": [{"role": "trainer", "sku": sku, "count": count,
                                       "cpu_m": cpu, "ram_bytes": ram * GIB, "vram_bytes": m["vram_gib"] * GIB}],
            "backend": "arena-opaque-profile", "backend_version": point["source_commit"],
            "parallelism": None, "accumulation": None, "microbatch": None,
            "zero_stage": None, "offload_target": None, "activation_checkpointing": None,
            "source_binding": binding if multiplier == 1. else f"{binding}/synthetic/{label}",
            "topology_class": "same-node",
            "timing": {"evidence": "PUBLIC_PROFILE" if multiplier == 1. else "SYNTHETIC_PROFILE",
                       "seconds_per_step": point["step_time_s"] * multiplier,
                       "sku": sku, "gpu_count": count, "global_batch": m["batch"],
                       "source_binding": binding, "locator": DATABASE, "revision": point["source_commit"],
                       "key": [["row", binding], ["sensitivity_class", group], ["multiplier", str(multiplier)]]}}


def scenario(cfg, points, key, n, seed):
    spec = cfg["scenes"][key]
    categories = [tuple(c) for c in spec["classes"]]
    cluster = {"schema_version": 1, "resource_class": "EXPLICIT_SIMULATION_RESERVATION", "nodes": [
        {"id": f"n{i}", "cpu_m": cpu, "ram_bytes": ram * GIB, "numa": [],
         "gpus": [{"id": f"n{i}/g{j}", "sku": sku, "vram_bytes": (40 if sku == "a100" else 32) * GIB}
                  for j in range(spec["nodes_gpu_slots"])]}
        for i, (sku, cpu, ram) in enumerate(spec["nodes"])]}
    types = {}
    for label, sku in dict.fromkeys(categories):
        m = cfg["models"][label]
        rank = spec["rank"][label]
        variant = offer(m, sku, points[label, sku, 1], "lean-1gpu", label, rank[0], m["lean_multiplier"])
        wide = offer(m, sku, points[label, sku, 2], "wide-2gpu", label, rank[1])
        plans = [variant, wide]
        if key == "B":
            plans.append(offer(m, sku, points[label, sku, 1], "ram-heavy-1gpu", label,
                               (rank[0][0], rank[0][1] * 2)))
        types[f"{label}-{sku}"] = {"model": m["model"], "arena_variant": m["variant"],
                                    "identity": f"h39/{key}/{label}/{sku}/{m['variant']}-{m['batch']}/fixed-SKU",
                                    "global_batch": m["batch"], "plans": plans, "dtype": "UNKNOWN",
                                    "optimizer": "UNKNOWN", "training_semantics": "Arena published iteration as modeled optimizer step"}
    rng = Random(seed)
    jobs = []
    times = spec["arrivals"]
    for bin_idx, at in enumerate(times):
        size = n // len(times) + int(bin_idx < n % len(times))
        labels = [categories[(bin_idx + i) % len(categories)] for i in range(size)]
        rng.shuffle(labels)
        for label, sku in labels:
            jobs.append({"id": f"j{len(jobs):02}", "workload": f"{label}-{sku}",
                         "arrival_s": at, "steps": rng.choice(spec["steps"])})
    workload = {"schema_version": 1, "resource_class": "EXPLICIT_SIMULATION_RESERVATION",
                "workload_types": types, "jobs": jobs}
    return workload, cluster


def freeze(out):
    cfg = read(DESIGN)
    for system in ("arena", "rubick", "sia"):
        actual = subprocess.check_output(["git", "-C", str(ROOT / "upstream" / system), "rev-parse", "HEAD"], text=True).strip()
        if actual != cfg["upstream"][system]:
            raise ValueError(f"Shipped upstream {system} differs from the study baseline")
    out.mkdir(parents=True, exist_ok=True)
    points = load_arena(cfg)
    write(out / "source_evidence.json", {"arena_rows": list(points.values()), "arena_database_sha256": digest(ROOT / DATABASE),
                                        "disjoint_profiles": source_dossiers(cfg)})
    menu_rows = []
    cases = {}
    for scene, spec in cfg["scenes"].items():
        for i, (size, seed) in enumerate(zip(spec["sizes"], spec["seeds"], strict=True), start=1):
            key = f"{scene}{i}"
            workload, cluster = scenario(cfg, points, scene, size, seed)
            write(out / f"{key}.workload.json", workload)
            write(out / f"{key}.cluster.json", cluster)
            cases[key] = {"seed": seed, "jobs": size, "scene": scene}
            for label, record in workload["workload_types"].items():
                for p in record["plans"]:
                    group, = p["groups"]
                    base = p["timing"]
                    menu_rows.append({
                        "case": key, "workload": label, "model": record["model"], "batch": record["global_batch"],
                        "profile_shape": p["name"], "sku": group["sku"], "gpu_count": group["count"],
                        "parallelism": p["parallelism"], "step_time_s": base["seconds_per_step"],
                        "throughput_samples_s": record["global_batch"] / base["seconds_per_step"],
                        "cpu_m_per_rank": group["cpu_m"], "ram_bytes_per_rank": group["ram_bytes"],
                        "vram_bytes_per_gpu": group["vram_bytes"], "resource_evidence_type": "SYNTHETIC",
                        "evidence_type": "SYNTHETIC" if base["evidence"] == "SYNTHETIC_PROFILE" else "PUBLIC_MEASURED",
                        "provenance": base,
                    })
    write(out / "profile_catalog.json", menu_rows)
    native_files = ("benchmark/small.json", "experiments/hera/h3_8/inputs/rubick_native.csv", "hera/search/defaults.json")
    schedules = [(f"{scene}{i}", p) for scene in ("A", "C") for i in (1, 2, 3) for p in cfg["primary_policies"]]
    schedules.extend(tuple(x) for x in cfg["secondary"])
    assert len(schedules) + 2 == cfg["replay_limit"]
    write(out / "manifest.json", {
        "baseline": cfg["base"], "upstream": cfg["upstream"], "design_sha256": digest(DESIGN), "cases": cases,
        "controlled": schedules, "native": ["arena", "rubick"], "actual_replay_cap": cfg["replay_limit"],
        "native_or_search_input_sha256": {k: digest(ROOT / k) for k in native_files},
        "input_sha256": {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=INPUTS)
    freeze(parser.parse_args().out)
