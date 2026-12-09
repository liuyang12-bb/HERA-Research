"""Verify archived cohort accounting, placement coverage, and H2.7 result checksums."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .gpu_summary import summarize
from .model import DESIGN, ROOT, read_groups
from .replay import POLICIES


DEFAULT = Path(__file__).with_name("results")
HASHES = "SHA256SUMS.txt"


def _digest(path):
    with path.open("rb") as stream:
        h = sha256()
        while data := stream.read(2**20):
            h.update(data)
        return h.hexdigest()


def _jsonl(path):
    with gzip.open(path,"rt",encoding="utf-8") as doc:
        for line in doc:
            yield json.loads(line)


def _csv(path):
    with path.open(newline="",encoding="utf-8") as doc:
        return list(csv.DictReader(doc))


def verify_cluster(path, cfg):
    traces = _csv(path/"trace_metrics.csv")
    jobs = _csv(path/"jobs.csv")
    inputs = {r["trace_id"]:r for r in _jsonl(path/"trace_inputs.jsonl.gz")}
    per_run = defaultdict(list)
    for job in jobs:
        per_run[job["trace_id"],job["policy"]].append(job)
    modes = Counter(row["mode"] for row in traces)
    shape = cfg["scale_out"]
    time_scale = cfg["time_scale"]
    sweep = cfg["sensitivity"]
    per_sensitivity = len(sweep["conditions"])*len(sweep["seeds"])*len(POLICIES)
    expected = {
        "main":len(cfg["resource_conditions"])*len(cfg["workloads"]["gaps_seconds"])*len(cfg["seed_list"])*len(POLICIES),
        "scale_out":len(shape["conditions"])*len(shape["seeds"])*len(POLICIES),
        "time_scale":len(time_scale["cases"])*len(time_scale["factors"])*len(POLICIES),
        "heldout_time":per_sensitivity,
        **{f"ram_headroom_{h:.2f}":per_sensitivity for h in sweep["ram_headrooms"]},
    }
    if dict(modes)!=expected:
        raise ValueError("Archived policy runs do not match the frozen matrix")
    if len(per_run)!=len(traces) or set(per_run)!={(trace,name) for trace in inputs for name in POLICIES}:
        raise ValueError("Missing or repeated complete submission cohorts")
    main_seed = {}
    for name,doc in inputs.items():
        if doc["mode"]!="main":
            continue
        key = doc["load"],doc["seed"]
        if main_seed.setdefault(key,doc["jobs"])!=doc["jobs"]:
            raise ValueError("Budgets changed the common arrival and length sequences")
    for row in traces:
        trace = inputs[row["trace_id"]]
        cohort = per_run[(row["trace_id"],row["policy"])]
        if (trace["candidate_pool_sha256"]!=row["candidate_pool_sha256"] or len(cohort)!=int(row["submitted"])
                or [r["job"] for r in cohort] != [r["job"] for r in trace["jobs"]]):
            raise ValueError("Run differs from the shared trace or candidate catalogue")
        done = [j for j in cohort if j["status"]=="COMPLETED"]
        if len(done)!=int(row["completed"]) or not isclose(float(row["completion_rate"]),len(done)/len(cohort)):
            raise ValueError("Completion rate differs from the submission cohort")
        if len(done)==len(cohort):
            checks = ((mean(float(j["completion_seconds"])-float(j["arrival_seconds"]) for j in done),"mean_jct_seconds"),
                      (mean(float(j["start_seconds"])-float(j["arrival_seconds"]) for j in done),"mean_wait_seconds"),
                      (max(float(j["completion_seconds"]) for j in done)-min(float(j["arrival_seconds"]) for j in done),
                       "makespan_seconds"))
            if any(not isclose(calc,float(row[key]),abs_tol=1e-9) for calc,key in checks):
                raise ValueError("Complete-cohort statistics do not match logged timestamps")
        elif any(row[x] for x in ("mean_jct_seconds","mean_wait_seconds","makespan_seconds")):
            raise ValueError("An incomplete cohort was reported as complete")
    aggregates = json.loads((path/"summary.json").read_text(encoding="utf-8"))
    if not all(x["identical_choices_and_scaled_intervals"] for x in aggregates["time_scale_checks"]):
        raise ValueError("Failed archived time scaling")
    for log in _jsonl(path/"decisions.jsonl.gz"):
        metric = log["metrics"]
        doc = inputs[metric["trace_id"]]
        cap = {}
        for b in doc["budgets"]:
            node = b["node_id"]
            cap[f"CPU/{node}"] = b["cpuAvailable"]
            cap[f"HOST_RAM/{node}"] = b["ramAvailableMiB"]*2**20
            for gpu in b["gpu_ids"]:
                cap[f"GPU_SLOT/{node}/{gpu}"] = 1
                cap[f"VRAM/{node}/{gpu}"] = b["gpu_capacity_bytes_each"]
        for key,value in log["peak_ledger_reservations"].items():
            if key not in cap or value>cap[key]:
                raise ValueError(f"Unrecognized or exceeded resource domain {key}")
    sources = json.loads((path/"profile_model.json").read_text(encoding="utf-8"))
    if sources["physical_archive_sha256"]!=_digest(ROOT/cfg["profile_archive"]):
        raise ValueError("H2.6 primary source digest changed")
    print(f"{len(inputs)} trace cases, {len(traces)} policy runs and {len(jobs)} job rows verified")


def verify(results, write):
    cfg = json.loads(DESIGN.read_text(encoding="utf-8"))
    verify_cluster(results/"cluster",cfg)
    gpu = results/"gpu"
    if gpu.is_dir():
        value = summarize(gpu,cfg,read_groups(cfg))
        archived = json.loads((gpu/"summary.json").read_text(encoding="utf-8"))
        if value != archived:
            raise ValueError("Long-window summary differs from raw logs")
        print(f"Long-window matrix: {value['counts']}")
    manifest = "".join(f"{_digest(p)}  {p.relative_to(results).as_posix()}\n"
                       for p in sorted(results.rglob("*")) if p.is_file() and p.name!=HASHES)
    dest = results/HASHES
    if write:
        dest.write_text(manifest,encoding="utf-8",newline="\n")
    elif dest.read_text(encoding="utf-8")!=manifest:
        raise ValueError("H2.7 file checksum mismatch")
    print(f"{len(manifest.splitlines())} SHA256 entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=DEFAULT)
    parser.add_argument("--write-manifest",action="store_true")
    args = parser.parse_args()
    verify(args.results,args.write_manifest)


if __name__=="__main__":
    main()
