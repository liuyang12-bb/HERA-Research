"""Materialize the declared CPU-only comparisons from pinned measured solo profiles."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from hera_sim.config import read, write

ROOT = Path(__file__).resolve().parents[3]
H37 = ROOT / "research/implementation/hera/h3_7/results"
INPUTS = Path(__file__).with_name("inputs")
GIB = 2**30
PROFILE_CLASS = "EXPLICIT_SIMULATION_RESERVATION"
VIEWS = ("HERA-queue", "HERA-local", "Arena-normal", "Arena-lean", "Rubick-normal", "Rubick-lean",
         "HERA-fixed-normal", "HERA-fixed-lean")


def cluster(sku, ram):
    return {"schema_version": 1, "resource_class": PROFILE_CLASS, "nodes": [
        {"id": f"n{i}", "cpu_m": 8000, "ram_bytes": ram, "numa": [],
         "parent_cpu_budget": {"id": f"virtual-parent-n{i}", "capacity_basis_points": 10000},
         "gpus": [{"id": f"virtual-n{i}/g{j}", "sku": sku, "vram_bytes": 6 * GIB} for j in range(2)]}
        for i in range(4)]}


def workload(profiles, trace, ram_by_type):
    types = {}
    for label, census in profiles.items():
        plans = []
        template = census["plans"]["normal"]
        training = template["training"]
        for name in ("normal", "cpu-lean"):
            proof = census["plans"][name]
            binding = proof["binding"]["plan_id"]
            sku = proof["device"]["sku"]
            plans.append({"name": name, "groups": [
                {"role": "trainer", "sku": sku, "count": 1, "cpu_m": 2000, "ram_bytes": ram_by_type[label],
                 "vram_bytes": GIB // 2}],
                "source_binding": binding, "backend": "pytorch", "backend_version": proof["runtime"]["torch"],
                "parallelism": {"dp": 1, "pp": 1, "tp": 1},
                "microbatch": training["microbatch"], "accumulation": training["accumulation"],
                "parent_cpu_budget_basis_points": 10000 if name == "normal" else 5000,
                "timing": {"evidence": "MEASURED_TRAINING_SOLO", "seconds_per_step": proof["step_time"]["median"],
                           "sku": sku, "gpu_count": 1, "global_batch": training["global_batch"],
                           "source_binding": binding, "key": [["measurement_plan_id", binding]],
                           "locator": proof["source_file"], "revision": proof["source_sha256"]}})
        stage = "h35" if label == "low" else "h26"
        types[label] = {"model": training["model"], "identity": template["binding"]["workload_id"],
                        "benchmark_stage": stage, "dtype": "float32", "optimizer": training["optimizer"],
                        "global_batch": training["global_batch"], "plans": plans,
                        "training_semantics": f"{stage} fixed solo CIFAR-10 measurement, no added co-location delay"}
    return {"schema_version": 1, "resource_class": PROFILE_CLASS, "workload_types": types,
            "jobs": [{"id": f"j{i:02}", "workload": e["workload_type"], "arrival_s": e["at_s"],
                      "steps": e["optimizer_steps"]} for i, e in enumerate(trace)]}


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    source = H37 / "source_profiles.json"
    traces = H37 / "frozen_traces.json"
    measurements = read(source)
    historical = read(traces)
    sku = measurements["low"]["plans"]["normal"]["device"]["sku"]
    normal_ram = dict.fromkeys(measurements, GIB)
    mixed_ram = {"low": GIB, "middle": GIB * 3 // 2, "high": 2 * GIB}
    staged = sorted(historical["C-staggered"] * 2, key=lambda x: x["at_s"])
    spec = {"tight24": (historical["B-tight"], 8 * GIB, normal_ram),
            "staggered48": (staged, 3 * GIB, mixed_ram)}
    cases = []
    for name, (trace, ram, demands) in spec.items():
        counts = dict(Counter(row["workload_type"] for row in trace))
        write(out / f"{name}.workload.json", workload(measurements, trace, demands))
        write(out / f"{name}.cluster.json", cluster(sku, ram))
        cases.append({"name": name, "counts": counts, "number_jobs": len(trace), "views": list(VIEWS),
                      "ram_by_type_bytes": demands, "ram_capacity_bytes": ram})
    write(out / "manifest.json", {
        "baseline": "9142b9b2cb4e663afb4f6f96c6fc77a80fe260fc",
        "profile_inputs": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in (source, traces)},
        "suite": cases, "physical_pair": None,
        "controlled_budget": {"budget_mode": "deterministic_replay", "diagnostics": "off", "retry_s": 1.},
        "joint_limits": {"waiting": 32, "plans_per_job": 2, "combinations": 256, "beam_width": 4,
                         "placements_per_plan": 8, "known_releases": 32},
        "assumptions": ["virtual same-SKU GPU slots", "measured solo seconds per step with no added co-location penalty",
                        "all CPU millicores, host RAM, VRAM, parent reservations and capacity are simulation contracts",
                        "staggered48 synthetic RAM complementarity is independent of measured RSS"],
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=INPUTS)
    generate(p.parse_args().out)
