"""Validate and summarize the long-window measurements without changing the main curve."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from experiments.hera.h2_5.profiles import stat, validate

from .long_window import BASE_DESIGN, MODULE, trials
from .model import DESIGN, read_groups


def _rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def summarize(folder, cfg, groups):
    from jsonschema import Draft202012Validator
    source = Path(__file__).with_name("long_window.py").read_bytes()
    hashes = {"repository_lf":sha256(source).hexdigest(),
              "windows_final_crlf":sha256(source.rstrip(b"\r\n")+b"\r\n").hexdigest()}
    base = json.loads(BASE_DESIGN.read_text(encoding="utf-8"))
    design = cfg["gpu_extension"]
    models = base["models"]
    schema_path = Path(__file__).parents[1]/"h2_5"/"profile.schema.json"
    schema = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))
    planned = {t["id"]:t for t in trials(design,models)}
    attempts = [json.loads(s) for s in (folder/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    observed = {a["trial"]["id"]:a for a in attempts}
    if len(attempts)!=len(observed) or {key:a["trial"] for key,a in observed.items()} != planned:
        raise ValueError("Long-window attempts differ from the frozen 18-run matrix")
    raw = _rows(folder/"profiles.jsonl.gz")
    count = Counter()
    rows = defaultdict(list)
    raw_ids = set()
    physical = {g.profile["plan"]["name"]:g.profile for g in groups}
    short = {g.profile["plan"]["name"]:g for g in groups}
    for row in raw:
        trial = row["trial"]
        job_id, name = trial["id"],trial["plan_name"]
        if job_id in raw_ids or planned[job_id]!=trial or observed[job_id]["status"]!=row["status"]:
            raise ValueError("Training rows and attempted trials do not match")
        raw_ids.add(job_id)
        if row["status"] != "COMPLETE":
            continue
        measured = row["profile"]
        schema.validate(measured)
        validate(measured)
        digest = measured["evidence"]["collector_sha256"]
        count[digest] += 1
        reference = physical[name]
        if (measured["workload"] != reference["workload"] or measured["plan"] != reference["plan"]) or (
                measured["device"] != reference["device"] or measured["environment"] != reference["environment"]):
            raise ValueError("Long-window experiment changed the H2.6 applicable identity or controls")
        if digest not in hashes.values():
            raise ValueError("Unrecognized long-window collector source")
        measured_steps = len(row["steps"])
        if (measured_steps<design["minimum_measured_steps"] or row["measured_seconds"]<design["minimum_measured_seconds"]
                or row["warmup_steps"]<design["warmup_steps"] or
                row["continuous_steps_available"]<=measured_steps+row["warmup_steps"]+1):
            raise ValueError("Long-window measurement did not meet unconstrained steady data supply requirements")
        block = row["blocks"]
        first,last = block[0]["mean_step_seconds"],block[-1]["mean_step_seconds"]
        end_points = design["block_steps"]
        first_equal = mean(s["step_seconds"] for s in row["steps"][:end_points])
        last_equal = mean(s["step_seconds"] for s in row["steps"][-end_points:])
        rows[name].append({
            "id":job_id,"repeat":trial["repeat"],"seed":trial["seed"],"steps":measured_steps,
            "measured_seconds":row["measured_seconds"],
            "step_distribution":measured["metrics"]["performance"]["optimizer_step"]["value"],
            "blocks":block,"first_recorded_block_seconds":first,"last_recorded_block_seconds":last,
            "last20_minus_first20_pct":100*(last_equal-first_equal)/first_equal,
        })
    if {key for key,a in observed.items() if a["status"]=="COMPLETE"}-raw_ids:
        raise ValueError("Attempt claimed success without an archived long-window profile")
    output = {}
    for name,repeats in sorted(rows.items()):
        old = short[name]
        centers = [r["step_distribution"]["mean"] for r in repeats]
        short_means = {r["repeat_index"]:r["metrics"]["performance"]["optimizer_step"]["value"]["mean"]
                       for r in old.records}
        output[name] = {"complete":len(repeats),"long_repeat_means_seconds":stat(centers),
                        "short_repeat_means_seconds":stat(list(short_means.values())),
                        "last20_minus_first20_pct":stat([r["last20_minus_first20_pct"] for r in repeats]),
                        "long_minus_short_matching_seed_seconds":stat([r["step_distribution"]["mean"]-short_means[r["repeat"]]
                                                                       for r in repeats]),
                        "repeats":repeats}
    pairing = {}
    for model in models:
        base_plan = rows.get(f"{model}-w2-q1000",[])
        base_by_seed = {r["seed"]:r["step_distribution"]["mean"] for r in base_plan}
        for quota in (2000,4000):
            records = rows.get(f"{model}-w2-q{quota}",[])
            pairing[f"{model}-q{quota}-minus-q1000"] = stat([
                r["step_distribution"]["mean"]-base_by_seed[r["seed"]] for r in records if r["seed"] in base_by_seed])
    return {"data_class":"MEASURED_TRAINING_LONG_WINDOW","adoption":design["scope"],"collector_module":MODULE,
            "source_hash_variants":hashes,"source_hash_samples":dict(count),
            "counts":dict(Counter(a["status"] for a in attempts)),"complete_by_plan":output,"paired_quota_contrasts":pairing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    options = parser.parse_args()
    cfg = json.loads(DESIGN.read_text(encoding="utf-8"))
    document = summarize(options.archive,cfg,read_groups(cfg))
    (options.archive/"summary.json").write_text(json.dumps(document,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                                               encoding="utf-8",newline="\n")
    print(document["counts"])


if __name__ == "__main__":
    main()
