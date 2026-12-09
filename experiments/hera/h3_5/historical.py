"""Recompute paired H2.6 evidence from pinned seven-step repeats, without retraining."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from experiments.hera.h2_5.collect import write_json
from experiments.hera.h2_5.profiles import validate


ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT/"experiments/hera/h2_6/results"


def summarize(root=ARCHIVE):
    manifest = dict((path, digest) for digest, path in
                    (line.split("  ", 1) for line in (root/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()))
    name = "A/calibration.jsonl.gz"
    source = root/name
    actual = sha256(source.read_bytes()).hexdigest()
    if actual != manifest[name]:
        raise ValueError("H2.6 archive hash mismatch")
    records = defaultdict(dict)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for value in map(json.loads, stream):
            trial = value["trial"]
            if trial["model"]!="resnet18_cifar" or trial["workers"]!=2 or trial["quota_bp"] not in (2000, 4000):
                continue
            p = value["profile"]
            validate(p)
            control = p["plan"]["controls"]
            assert control["cpu_unit"]=="windows_job_cycle_basis_points" and control["cpu_value"]==trial["quota_bp"]
            assert p["plan"]["global_batch"]==32 and p["plan"]["microbatch"]==16
            assert len(value["raw_steps"])==7 and trial["repeat"] not in records[trial["quota_bp"]]
            metric = p["metrics"]
            records[trial["quota_bp"]][trial["repeat"]] = {
                "run_id": trial["id"], "seed": p["seed"], "binding": p["binding"],
                "gpu_uuid": p["device"]["uuid"], "dataset_sha256": p["workload"]["dataset"]["content_sha256"],
                "measured_steps": len(value["raw_steps"]), "step_mean_s": mean(s["step_seconds"] for s in value["raw_steps"]),
                "steady_wall_s": metric["performance"]["wall"]["value"], "cpu_seconds": metric["cpu"]["time"]["value"],
                "job_commit_peak_bytes": metric["host_ram"]["job_commit_peak"]["value"],
                "rss_peak_bytes": metric["host_ram"]["process_tree_rss_peak"]["value"]}
    assert set(records)=={2000,4000} and set(records[2000])==set(records[4000])==set(range(5))
    pairs = []
    for repeat in sorted(records[2000]):
        lean, normal = records[2000][repeat], records[4000][repeat]
        for key in ("seed", "gpu_uuid", "dataset_sha256", "measured_steps"):
            assert lean[key]==normal[key]
        pairs.append({"repeat": repeat, "normal": normal, "cpu_lean": lean,
                      "lean_over_normal_wall": lean["steady_wall_s"]/normal["steady_wall_s"],
                      "lean_minus_normal_step_s": lean["step_mean_s"]-normal["step_mean_s"]})
    return {"source": "HISTORICAL_H2_6_MEASURED_TRAINING_ARCHIVE", "archive": name, "sha256": actual,
            "window": "2 warmup plus 7 steady steps; source configuration uses the H2.6 native Job caps",
            "pairs": pairs, "medians": {role: {key: median(row[role][key] for row in pairs) for key in
                ("step_mean_s", "steady_wall_s", "cpu_seconds", "job_commit_peak_bytes", "rss_peak_bytes")}
                for role in ("normal", "cpu_lean")},
            "median_paired_wall_ratio": median(row["lean_over_normal_wall"] for row in pairs),
            "median_paired_step_delta_s": median(row["lean_minus_normal_step_s"] for row in pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, summarize())


if __name__ == "__main__":
    main()
