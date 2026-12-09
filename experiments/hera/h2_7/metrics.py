"""Paired trace summaries and seed-clustered percentile bootstrap intervals."""

from collections import Counter, defaultdict
import math
import random
from statistics import mean, median


BASELINES = ("FastestFeasible","KneeBestFit")


def pairs(matrix):
    hera = matrix["HERA"]
    for baseline in BASELINES:
        row = matrix[baseline]
        result = {key:hera[key] for key in ("trace_id","mode","condition","load","seed","scale")}
        result["baseline"] = baseline
        for metric in ("mean_jct_seconds","mean_wait_seconds","makespan_seconds","host_blocked_idle_gpu_seconds"):
            h,b = hera[metric],row[metric]
            delta = h-b if h is not None and b is not None else None
            result[f"{metric}_hera"] = h
            result[f"{metric}_baseline"] = b
            result[f"{metric}_delta"] = delta
        diff = result["mean_jct_seconds_delta"]
        b = row["mean_jct_seconds"]
        result["jct_relative_pct"] = None if diff is None or not b else 100*diff/b
        result["jct_outcome"] = ("incomplete" if diff is None else "tie" if math.isclose(diff,0.,abs_tol=1e-9)
                                 else "improvement" if diff<0 else "regression")
        yield result


def _quantile(values, p):
    order = sorted(values)
    at = (len(order)-1)*p
    lower = int(at)
    alpha = at-lower
    return order[lower]*(1-alpha)+order[min(lower+1,len(order)-1)]*alpha


def _bootstrap(rows, key, cfg):
    seeds = defaultdict(list)
    for row in rows:
        if row[key] is not None:
            seeds[row["seed"]].append(row[key])
    if not seeds:
        return None
    groups = list(seeds.values())
    rng = random.Random(cfg["seed"])
    totals = [(sum(v),len(v)) for v in groups]
    results = []
    for _ in range(cfg["draws"]):
        sample = rng.choices(totals,k=len(totals))
        results.append(sum(x for x,_ in sample)/sum(n for _,n in sample))
    tail = (1-cfg["level"])/2
    points = [v for group in groups for v in group]
    return {"paired_traces":len(points),"seed_clusters":len(groups),"mean":mean(points),"median":median(points),
            "min":min(points),"max":max(points),"interval":[_quantile(results,tail),_quantile(results,1-tail)]}


def summary(compare, metrics, cfg):
    def details(rows):
        counts = Counter(row["jct_outcome"] for row in rows)
        return {"jct_outcomes":{key:counts[key] for key in ("improvement","tie","regression","incomplete")},
                "jct_delta_seconds":_bootstrap(rows,"mean_jct_seconds_delta",cfg["bootstrap"]),
                "jct_relative_pct":_bootstrap(rows,"jct_relative_pct",cfg["bootstrap"])}
    output = {"main_by_budget":{},"main_by_load":{},"main_overall":{},"additional":{}}
    main = [p for p in compare if p["mode"]=="main"]
    for budget in cfg["resource_conditions"]:
        output["main_by_budget"][budget] = {
            b:details([r for r in main if r["condition"]==budget and r["baseline"]==b]) for b in BASELINES}
        for load in cfg["workloads"]["gaps_seconds"]:
            output["main_by_load"][f"{budget}/{load}"] = {
                b:details([r for r in main if r["condition"]==budget and r["load"]==load and r["baseline"]==b])
                for b in BASELINES}
    for b in BASELINES:
        output["main_overall"][b] = details([r for r in main if r["baseline"]==b])
    for mode in sorted({r["mode"] for r in compare if r["mode"]!="main"}):
        output["additional"][mode] = {
            b:details([r for r in compare if r["mode"]==mode and r["baseline"]==b]) for b in BASELINES}
    fields = ("mean_jct_seconds","mean_wait_seconds","makespan_seconds","completion_rate","gpu_reservation",
              "cpu_reservation","ram_reservation","host_blocked_idle_seconds","host_blocked_idle_gpu_seconds","scheduler_wall_ns")
    cohorts = defaultdict(list)
    for row in metrics:
        cohorts[row["mode"],row["condition"],row["load"],row["policy"]].append(row)
    summaries = {}
    for label,rows in cohorts.items():
        summaries["/".join(label)] = {
            key:{"mean":mean(known),"median":median(known),"n":len(known)} if (known := [r[key] for r in rows if r[key] is not None])
            else None for key in fields
        }
    output["policy_metrics"] = summaries
    return output
