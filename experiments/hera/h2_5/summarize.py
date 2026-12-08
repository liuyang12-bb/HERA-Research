"""Archive statistics and matched solo/cohost contrasts, without mixing placements."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.hera.h2_3.run_evaluation import write_csv,write_json

from .profiles import METRICS, stat
from .real_adapter import RealProfileAdapter,coverage_rows


def comparable(first,second):
    if any(first["binding"][key]!=second["binding"][key] for key in ("workload_id","plan_id","gpu_configuration_id")):
        raise ValueError("Cohost/solo measurement identities diverge")
    if first["device"]["uuid"]!=second["device"]["uuid"]:
        raise ValueError("Cohost/solo physical GPU diverges")
    left,right = ({k:v for k,v in row["environment"].items() if k!="cohost"} for row in (first,second))
    if left!=right or first["seed"]!=second["seed"] or len(first["steps"])!=len(second["steps"]):
        raise ValueError("Cohost/solo environment or repeat does not match")


def match_key(profile):
    """Identity of a repeat at the same host and affinity, excluding cohost controls."""
    env = profile["environment"]
    return (profile["binding"]["plan_id"],profile["repeat_index"],profile["device"]["uuid"],
            env["host_label"],env["os_version"],tuple(env["cpu_affinity"]))


def paired_concurrency(adapter):
    solo,cohost = {},{}
    for group in adapter.groups:
        for profile in group.records:
            if group.phase=="SOLO":
                key = match_key(profile)
                if key in solo:
                    raise ValueError("Multiple solo profiles for a single paired identity")
                solo[key] = profile
            elif group.phase=="CONCURRENT":
                env = profile["environment"]["cohost"]
                key = env["id"],profile["repeat_index"],profile["binding"]["placement_id"]
                cohost.setdefault(key,[]).append(profile)
    pairs,missing = [],[]
    for (name,repeat,_),tentative in sorted(cohost.items()):
        if len(tentative)!=2 or any(match_key(p) not in solo for p in tentative):
            missing.append({"pair":name,"repeat":repeat,"reason":"Incomplete measured pair or missing matching solo"})
            continue
        cohort = sorted(tentative,key=lambda p:p["plan"]["name"])
        compared = []
        for p in cohort:
            reference = solo[match_key(p)]
            comparable(p,reference)
            observations = {}
            for group,key in (("performance","wall"),("performance","optimizer_step"),("cpu","time"),
                              ("cpu","sampled_peak"),("cpu","throttled_events"),("host_ram","process_tree_rss_peak"),
                              ("host_ram","job_commit_peak"),("gpu","vram_allocated_peak"),("gpu","busy")):
                observations[f"{group}_{key}"] = {
                    "solo":reference["metrics"][group][key],"concurrent":p["metrics"][group][key],
                }
            compared.append({"configuration":p["plan"]["name"],"solo_run_id":reference["run_id"],
                             "concurrent_run_id":p["run_id"],"observations":observations})
        solo_sum = sum(x["observations"]["performance_wall"]["solo"]["value"] for x in compared)
        starts = [r["steady_start_unix_ns"] for r in cohort]
        ends = [r["steady_end_unix_ns"] for r in cohort]
        pairs.append({"pair":name,"repeat":repeat,"data_class":"MEASURED_TRAINING","members":compared,
                      "cohost_limit_bytes":cohort[0]["metrics"]["host_ram"]["cohost_memory_limit"]["value"],
                      "cohost_peak_commit_bytes":cohort[0]["metrics"]["host_ram"]["cohost_commit_peak"]["value"],
                      "solo_sum_steady_seconds":solo_sum,"concurrent_span_seconds":(max(ends)-min(starts))/1e9,
                      "overlap_seconds":max(0,min(ends)-max(starts))/1e9})
    return {"pairs":pairs,"unmatched":missing,"solo_sum":stat([p["solo_sum_steady_seconds"] for p in pairs]),
            "concurrent_span":stat([p["concurrent_span_seconds"] for p in pairs])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles",nargs="+",required=True,type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--coverage",type=Path,required=True)
    args = parser.parse_args(argv)
    adapter = RealProfileAdapter(args.profiles)
    args.out.mkdir(parents=True,exist_ok=True)
    args.coverage.parent.mkdir(parents=True,exist_ok=True)
    coverage = list(coverage_rows(adapter))
    if not coverage:
        raise ValueError("No measured records to summarize")
    write_csv(args.coverage,coverage)
    group_rows = [{
        **group.coverage(),
        "metrics":{family:{name:group.metric_summary(family,name) for name in names}
                   for family,names in METRICS.items()},
    } for group in adapter.groups]
    write_json(args.out/"training_summary.json",{"data_class":"MEASURED_TRAINING","exact_groups":group_rows,
                                                "raw_profiles_by_phase":dict(Counter(group.phase for group in
                                                adapter.groups for _ in group.records))})
    data = paired_concurrency(adapter)
    write_json(args.out/"concurrency_summary.json",{"data_class":"MEASURED_TRAINING",**data})
    print(f"Verified {sum(row['repeats'] for row in coverage)} measurements in {len(coverage)} identities; {len(data['pairs'])} matched cohost pairs")


if __name__ == "__main__":
    main()
