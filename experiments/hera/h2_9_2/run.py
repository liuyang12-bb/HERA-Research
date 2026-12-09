"""Bounded CPU-only H2.9.2 experiment menu. No large or GPU execution entry."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark.fixture import DEFAULT_CONFIG, ROOT
from benchmark.run import omit_host_clock, run_case, write

DESIGN = Path(__file__).with_name("design.json")
GAVEL_CASES = ("gavel-native-default", "gavel-common-default", "gavel-common-reset60",
               "gavel-arrival_during_run", "gavel-waiting_future_arrival", "gavel-waiting_no_future_arrival")
HERA_CASES = ("hera-bounded-smoke", "hera-deterministic-a", "hera-deterministic-b")
COMMON_CASES = tuple(f"{policy}-{condition}" for condition in ("roomy", "cpu-tight", "ram-tight")
                     for policy in ("hera", "rubick"))
CASES = (*GAVEL_CASES, *HERA_CASES, "rubick-native-smoke", *COMMON_CASES)


def gavel_config(name, original, design):
    cfg = deepcopy(original)
    g = cfg["projections"]["gavel"]
    default = design["gavel"]["native_reset_s"]
    g["minimum_time_between_allocation_resets"] = default
    if name == "gavel-common-reset60":
        g["minimum_time_between_allocation_resets"] = design["gavel"]["comparison_reset_s"]
    for probe, trace in design["gavel"]["cases"].items():
        if name == f"gavel-{probe}":
            cfg["cluster"].update(nodes=1, cards_per_node=1)
            cfg.update(trace)
    return cfg


def single(name, out, design):
    if name in GAVEL_CASES:
        original = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        case_cfg = out.parent / "configs" / out.name
        write(case_cfg, gavel_config(name, original, design))
        native = "gavel-native" if name == "gavel-native-default" else "gavel-common"
        run_case(native, case_cfg, out)
    elif name in HERA_CASES:
        mode = "bounded" if name == "hera-bounded-smoke" else "deterministic_replay"
        run_case("hera-common", DEFAULT_CONFIG, out, budget_mode=mode)
    elif name == "rubick-native-smoke":
        from adapters.rubick import native_smoke
        write(out, native_smoke(design["rubick_smoke"]))
    else:
        from experiments.hera.h2_9_2.resource_replay import run
        policy, condition = name.split("-", 1)
        write(out, run(design["common"], condition, policy))


def suite(out):
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    summary = {"design_sha256": sha256(DESIGN.read_bytes()).hexdigest(), "cases": {}}
    for name in CASES:
        print(name, flush=True)
        result = out / f"{name}.json"
        with (out / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, "-m", "experiments.hera.h2_9_2.run",
                            "--case", name, "--out", str(result)], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=90)
        doc = json.loads(result.read_text(encoding="utf-8"))
        summary["cases"][name] = {"sha256": sha256(result.read_bytes()).hexdigest(),
                                  "metrics": doc.get("metrics"),
                                  "termination": doc.get("termination", doc.get("metadata", {}).get("termination")),
                                  "uncompleted_jobs": doc.get("uncompleted_jobs", [
                                      row["job_id"] for row in doc.get("jobs", []) if row["completion_s"] is None])}
    first, second = (json.loads((out / f"hera-deterministic-{r}.json").read_text(encoding="utf-8"))
                     for r in ("a", "b"))
    summary["deterministic_hera_equal_excluding_timing"] = omit_host_clock(first) == omit_host_clock(second)
    write(out / "summary.json", summary)
    if not summary["deterministic_hera_equal_excluding_timing"]:
        raise RuntimeError("The explicit HERA deterministic replay differed on repeat")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    design = json.loads(DESIGN.read_text(encoding="utf-8"))
    if design["schema_version"] != 1:
        raise ValueError("Unsupported H2.9.2 fixture schema")
    out = args.out.resolve()
    if args.case:
        single(args.case, out, design)
    else:
        suite(out)


if __name__ == "__main__":
    main()
