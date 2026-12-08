"""Aggregate exact H2.6 observations, matched contrasts, and demand-estimator errors."""

import argparse
from collections import Counter,defaultdict
from datetime import datetime
import gzip
import json
from math import ceil
from pathlib import Path

from experiments.hera.h2_5.collect import write_json
from experiments.hera.h2_5.profiles import stat,validate

from .collect import DESIGN


def load_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def percentile(values, fraction):
    ordered=sorted(values)
    return ordered[ceil(len(ordered)*fraction)-1] if ordered else None


def scalar(x,group,metric,value=None):
    v=x["profile"]["metrics"][group][metric]["value"]
    if value and v is not None:
        return v[value]
    return v


def signals(row):
    raw=row["raw_steps"]
    memory=row["memory_samples"]
    ballast=row["ballast"]
    evidence=row["profile"]["evidence"]
    elapsed=(datetime.fromisoformat(evidence["finished_at_utc"])-datetime.fromisoformat(evidence["started_at_utc"])).total_seconds()
    return {
        "step_mean_seconds":scalar(row,"performance","optimizer_step","mean"),
        "step_p50_seconds":scalar(row,"performance","optimizer_step","p50"),
        "step_p95_seconds":scalar(row,"performance","optimizer_step","p95"),
        "wall_seconds":scalar(row,"performance","wall"),
        "worker_elapsed_seconds":elapsed,
        "loader_wait_seconds_per_step":stat([s["loader_wait_seconds"] for s in raw])["mean"],
        "loader_wait_p95_seconds":stat([s["loader_wait_seconds"] for s in raw])["p95"],
        "cpu_time_seconds":scalar(row,"cpu","time"),
        "cpu_peak_cores_sampled":scalar(row,"cpu","sampled_peak"),
        "cpu_throttling_events":scalar(row,"cpu","throttled_events"),
        "cpu_throttling_seconds":scalar(row,"cpu","throttled_time"),
        "tree_rss_peak_bytes":scalar(row,"host_ram","process_tree_rss_peak"),
        "trainer_rss_peak_bytes":scalar(row,"host_ram","trainer_rss_peak"),
        "trainer_working_set_peak_bytes":max(p["trainer_working_set_bytes"] for p in memory),
        "job_commit_peak_bytes":scalar(row,"host_ram","job_commit_peak"),
        "pinned_microbatch_peak_bytes":scalar(row,"host_ram","pinned_input_microbatch_peak"),
        "pinned_total_bytes":scalar(row,"host_ram","pinned_total"),
        "numa_bytes":scalar(row,"host_ram","numa"),
        "device_busy_percent":scalar(row,"gpu","busy","mean"),
        "gpu_stream_seconds_per_step":scalar(row,"gpu","training_stream","mean"),
        "h2d_seconds_per_step":scalar(row,"gpu","h2d_stream","mean"),
        "gpu_idle_seconds":row["gpu_idle_seconds"],
        "vram_reserved_bytes":scalar(row,"gpu","vram_reserved_peak"),
        "vram_allocated_bytes":scalar(row,"gpu","vram_allocated_peak"),
        "cohost_commit_peak_bytes":row["cohost_peak_commit_bytes"],
        "page_faults_window":row["page_fault_count_window"],
        "system_available_min_bytes":min(p["available_bytes"] for p in memory),
        "ballast_bytes_touched":ballast["page_count_written"]*ballast["page_size_bytes"],
        "ballast_allocation_seconds":ballast["allocation_seconds"],
        "ballast_touch_seconds":ballast["page_touch_seconds"],
        "ballast_process_rss_change_bytes":ballast.get("process_rss_increase_after_touch_bytes"),
    }


def outcome(event):
    status=event["status"]
    if status in ("COMPLETE","EXPOSURE_UNVERIFIED"):
        return status
    log="\n".join(event.get(key) or "" for key in
                  ("collector_failure","worker_output","pressure_worker_output")).lower()
    if "available_memory_reserve" in log or "reserve" in log and "memoryerror:" in log:
        return "RAM_SAFETY_GUARD"
    if "torch.outofmemoryerror" in log or "cuda out of memory" in log:
        return "CUDA_ALLOCATION_FAILURE"
    if "guarded allocator budget" in log:
        return "GPU_SAFETY_GUARD"
    return "ACQUISITION_FAILURE"


def summaries(archive, logs):
    totals=defaultdict(list)
    records=defaultdict(list)
    def key(trial):
        return tuple(trial[k] for k in ("experiment","condition","model","workers","quota_bp","commit_mib","local_ballast_mib"))
    for event in logs:
        totals[key(event["trial"])].append(event)
    for row in archive:
        records[key(row["trial"])].append(row)
    all_groups=[]
    for k,attempts in sorted(totals.items()):
        captured=records.get(k,[])
        good=[row for row in captured if row["trial"]["experiment"]!="C" or row.get("exposure_verified",False)]
        metrics=defaultdict(list)
        for row in good:
            for name,value in signals(row).items():
                metrics[name].append(value)
        stats={name:{"known_repeats":sum(value is not None for value in values),
                     "statistics":stat([value for value in values if value is not None])
                     if not any(isinstance(value,dict) for value in values) else None}
               for name,values in metrics.items()}
        j=attempts[0]["trial"]
        all_groups.append({"design":{k:v for k,v in j.items() if k not in ("id","repeat")},
                           "attempts":len(attempts),"raw_captured":len(captured),
                           "completed":len(good),"failed":len(attempts)-len(good),
                           "outcomes":dict(Counter(outcome(event) for event in attempts)),"statistics":stats})
    return all_groups


def _diff(reference,challenger):
    return {k:(value-reference[k] if value is not None and reference[k] is not None and
               type(value) in (int,float) else None) for k,value in challenger.items()}


def paired_contrasts(archive, design):
    a_runs,singles,cohorts,ram={},{},{},{}
    for row in archive:
        t=row["trial"]
        model,repeat=t["model"],t["repeat"]
        if t["experiment"]=="A":
            a_runs[model,repeat,t["workers"],t["quota_bp"]]=row
            if t["workers"]==design["C"]["workers"] and t["quota_bp"]==design["C"]["quota_bp"]:
                singles[model,repeat]=row
        elif t["experiment"]=="B":
            ram[t["local_ballast_mib"],repeat]=row
        elif t["experiment"]=="C" and row.get("exposure_verified",False):
            cohorts[t["condition"],repeat,model]=row
    quota_pairs,worker_pairs=[],[]
    baseline_quota=min(design["A"]["primary_quota_bp"])
    comparison_workers=design["A"]["secondary_workers"]
    for (model,repeat,workers,quota),row in sorted(a_runs.items()):
        baseline=a_runs.get((model,repeat,workers,baseline_quota))
        if quota!=baseline_quota and baseline:
            quota_pairs.append({"model":model,"repeat":repeat,"workers":workers,"quota_bp":quota,
                                "baseline_bp":baseline_quota,"delta":_diff(signals(baseline),signals(row))})
        no_workers=a_runs.get((model,repeat,comparison_workers,quota))
        if workers!=comparison_workers and no_workers:
            worker_pairs.append({"model":model,"repeat":repeat,"workers":workers,"quota_bp":quota,
                                 "baseline_workers":comparison_workers,
                                 "delta":_diff(signals(no_workers),signals(row))})
    ram_pairs=[]
    for (level,rep),rid in sorted(ram.items()):
        if level and (0,rep) in ram:
            reference=ram[0,rep]
            ram_pairs.append({"level_mib":level,"repeat":rep,"base":reference["trial"]["id"],"pressure":rid["trial"]["id"],
                              "delta":_diff(signals(reference),signals(rid))})
    def controlled_identity(row):
        p=row["profile"]
        environment={k:v for k,v in p["environment"].items() if k!="cohost"}
        return tuple(p["binding"][k] for k in ("plan_id","workload_id","gpu_configuration_id")), p["device"], environment

    pairs=[]
    for (condition,rep,model),row in sorted(cohorts.items()):
        single=singles.get((model,rep))
        reference=cohorts.get(("gpu_only_reference",rep,model))
        if single and controlled_identity(row)!=controlled_identity(single):
            raise ValueError("C/solo comparison has differing plan or physical placement")
        if reference and controlled_identity(row)!=controlled_identity(reference):
            raise ValueError("C contrast compared different plans or physical placements")
        pairs.append({"condition":condition,"repeat":rep,"model":model,"trial":row["trial"]["id"],
                      "matched_solo":single["trial"]["id"] if single else None,
                      "matched_gpu_only":reference["trial"]["id"] if reference else None,
                      "delta_vs_solo":_diff(signals(single),signals(row)) if single else None,
                      "delta_vs_gpu_only":_diff(signals(reference),signals(row)) if reference else None,
                      "measurements":signals(row)})
    pair_groups=defaultdict(dict)
    for (c,rep,model),row in cohorts.items():
        pair_groups[c,rep][model]=row
    timing=[]
    for (condition,rep),by_model in sorted(pair_groups.items()):
        if len(by_model)!=len(design["models"]):
            continue
        same_solo=[singles[model,rep] for model in by_model if (model,rep) in singles]
        wall0=[scalar(x,"performance","wall") for x in same_solo]
        profiles=[r["profile"] for r in by_model.values()]
        starts=[p["steady_start_unix_ns"] for p in profiles]
        ends=[p["steady_end_unix_ns"] for p in profiles]
        observed=[row["companion"] for row in by_model.values()]
        wall_starts=[datetime.fromisoformat(p["evidence"]["started_at_utc"]) for p in profiles]
        wall_ends=[datetime.fromisoformat(p["evidence"]["finished_at_utc"]) for p in profiles]
        timing.append({"condition":condition,"repeat":rep,"overlap_seconds":max(0,min(ends)-max(starts))/1e9,
                       "makespan_seconds":(max(ends)-min(starts))/1e9,
                       "worker_cohort_elapsed_seconds":(max(wall_ends)-min(wall_starts)).total_seconds(),
                       "inferred_serial_solo_seconds":sum(wall0) if len(wall0)==len(by_model) else None,
                       "companion":observed[0]})
    interaction=[]
    for condition,rep,model in sorted(cohorts):
        if condition!="combined_increment":
            continue
        levels=("gpu_only_reference","cpu_only_increment","ram_only_increment","combined_increment")
        matched=[cohorts.get((level,rep,model)) for level in levels]
        if any(row is None for row in matched):
            continue
        base,cpu,ram,both=map(signals,matched)
        measures=("step_mean_seconds","loader_wait_seconds_per_step","wall_seconds","cpu_time_seconds")
        interaction.append({
            "repeat":rep,"model":model,
            "combined_minus_additive_delta":{key:both[key]-cpu[key]-ram[key]+base[key] for key in measures
                                             if all(part[key] is not None for part in (base,cpu,ram,both))},
        })
    return {"cpu_quota_paired":quota_pairs,"loader_workers_paired":worker_pairs,
            "ram_paired":ram_pairs,"cohost_individual_paired":pairs,"cohost_pair_timing":timing,
            "cohost_factorial_interaction":interaction}


def demand_calibration(archive,design):
    profiles=defaultdict(list)
    for row in archive:
        t=row["trial"]
        if t["experiment"]=="C" and not row.get("exposure_verified",False):
            continue
        binding=row["profile"]["binding"]
        tag=(*(binding[key] for key in ("workload_id","plan_id","gpu_configuration_id","placement_id")),
             t["experiment"],t["condition"])
        profiles[tag].append(row)
    result=[]
    for group in profiles.values():
        one=group[0]
        binding=one["profile"]["binding"]
        observed=[signals(x) for x in group]
        demands={}
        for key,scale,unit in (("cpu_peak_cores_sampled",1000,"millicores"),
                               ("tree_rss_peak_bytes",1,"bytes"),("vram_reserved_bytes",1,"bytes")):
            values=[entry[key]*scale if entry[key] is not None else None for entry in observed]
            known=[val for val in values if val is not None]
            q=percentile(known,design["D"]["empirical_quantile"])
            estimate=ceil(q*design["D"]["simulation_headroom"]) if q is not None else None
            predictions=[]
            for i,val in enumerate(values):
                training=[other for j,other in enumerate(values) if j!=i and other is not None]
                if training and val is not None:
                    projected=ceil(percentile(training,design["D"]["empirical_quantile"])*design["D"]["simulation_headroom"])
                    predictions.append({"repeat_id":group[i]["profile"]["repeat_id"],"held_out":val,
                                        "estimate":projected,"signed_error":projected-val,"undercovers":projected<val})
            demands[key]={"unit":unit,"observed_peak":max(known) if known else None,
                          "measured_average":stat(known)["mean"] if known else None,"measured_percentile":q,
                          "estimated_reservation":estimate,"estimated_status":"ESTIMATED" if estimate is not None else "UNKNOWN",
                          "certified_upper_bound":None,"certification":"UNKNOWN",
                          "leave_one_repeat_out":predictions}
        result.append({"binding":binding,"experiment":one["trial"]["experiment"],"condition":one["trial"]["condition"],
                       "model":one["trial"]["model"],"repeat_ids":[x["profile"]["repeat_id"] for x in group],
                       "resource_control":one["profile"]["plan"]["controls"],
                       "exposure":{"trainer_ballast_bytes":one["ballast"]["requested_bytes"],
                                   "companion_control":one["companion"]["control"] if one.get("companion") else None},
                       "software_version":{key:one["profile"]["environment"][key] for key in
                                           ("os","os_version","python","torch","torchvision","cuda","cudnn","numpy","psutil")},
                       "configured_allocator_limit":one["profile"]["plan"]["allocator_limit_bytes"],
                       "demand":demands})
    return result


def demand_error_summary(calibrated):
    trials=defaultdict(list)
    for group in calibrated:
        for name,data in group["demand"].items():
            trials[group["experiment"],name].extend(data["leave_one_repeat_out"])
    output={}
    for (phase,name),rows in trials.items():
        output.setdefault(phase,{})[name]={
            "held_out_repeats":len(rows),
            "undercovered":sum(row["undercovers"] for row in rows),
            "absolute_error":stat([abs(row["signed_error"]) for row in rows]),
            "relative_absolute_error":stat([abs(row["signed_error"])/row["held_out"] for row in rows if row["held_out"]>0]),
        }
    return output


def shared_context_summary(path):
    """Summarize the supplemental design separately from the process-isolated matrix."""
    rows=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_condition=defaultdict(list)
    measured={}
    cohort={}
    for row in rows:
        name=row["condition"]["name"]
        by_condition[name].append(row)
        if row["status"]!="COMPLETE":
            continue
        per_job={}
        for model,fields in row["models"].items():
            steps=fields["steps"]
            per_job[model]={
                "step_mean_seconds":stat([s["step_seconds"] for s in steps])["mean"],
                "step_p50_seconds":stat([s["step_seconds"] for s in steps])["p50"],
                "step_p95_seconds":stat([s["step_seconds"] for s in steps])["p95"],
                "loader_wait_seconds":stat([s["loader_wait_seconds"] for s in steps])["mean"],
                "gpu_stream_seconds":stat([s["gpu_training_seconds"] for s in steps])["mean"],
                "h2d_seconds":stat([s["h2d_seconds"] for s in steps])["mean"],
                "wall_seconds":fields["steady_wall_seconds"],
                "trainer_thread_cpu_seconds":fields["trainer_thread_cpu_seconds"],
            }
            measured[name,row["repeat"],model]=per_job[model]
        starts=[x["steady_start_unix_ns"] for x in row["models"].values()]
        ends=[x["steady_end_unix_ns"] for x in row["models"].values()]
        shared=row["shared"]
        dev=shared["device_samples"]
        busy=[s["device_gpu_busy_percent"] for s in dev if s["device_gpu_busy_percent"] is not None]
        cohort[name,row["repeat"]]={
            "makespan_seconds":(max(ends)-min(starts))/1e9,
            "overlap_seconds":max(0,min(ends)-max(starts))/1e9,
            "worker_wall_seconds":(datetime.fromisoformat(row["ended_at"])-datetime.fromisoformat(row["began_at"])).total_seconds(),
            "scope_cpu_seconds":row["job_accounting_after"]["cpu_seconds"]-row["job_accounting_before"]["cpu_seconds"],
            "scope_job_peak_commit_bytes":row["job_accounting_after"]["limit_memory_peak"],
            "process_tree_rss_peak_bytes":max(s["process_tree_rss_bytes"] for s in dev if s["process_tree_rss_bytes"] is not None),
            "scope_gpu_busy_percent":stat(busy)["mean"] if busy else None,
            "companion_cpu_seconds":row["companion"]["cpu_seconds"],
            "system_available_min_bytes":row["companion"]["min_available_bytes"],
        }

    def summarize(entries):
        return {key:stat([m[key] for m in entries if m[key] is not None]) for key in entries[0]} if entries else {}

    results={}
    deltas=[]
    for name,runs in by_condition.items():
        model_repeats=defaultdict(list)
        for (key,rep,model),delay in measured.items():
            if key==name:
                model_repeats[model].append(delay)
                comparison=measured.get(("gpu_only_reference",rep,model))
                if comparison is not None and name!="gpu_only_reference":
                    deltas.append({"condition":name,"repeat":rep,"model":model,"delta":_diff(comparison,delay)})
        results[name]={"attempts_captured":len(runs),"status":dict(Counter(row["status"] for row in runs)),
                       "model_statistics":{key:summarize(data) for key,data in model_repeats.items()},
                       "cohort_statistics":summarize([value for (key,_),value in cohort.items() if key==name])}
    controls=("gpu_only_reference","cpu_only_increment","ram_only_increment","combined_increment")
    interactions=[]
    for condition,rep,model in measured:
        if condition!="combined_increment":
            continue
        values=[measured.get((key,rep,model)) for key in controls]
        if all(value is not None for value in values):
            base,cpu,ram,both=(value["step_mean_seconds"] for value in values)
            interactions.append({"repeat":rep,"model":model,"combined_minus_additive_delta_seconds":both-cpu-ram+base,
                                 "combined_minus_cpu_delta_seconds":both-cpu})
    reference="gpu_only_reference"
    cohort_deltas=[{"condition":key,"repeat":rep,"delta":_diff(cohort[reference,rep],row)}
                   for (key,rep),row in cohort.items() if key!=reference and (reference,rep) in cohort]
    return {"scope":"MEASURED_TRAINING_SHARED_CUDA_CONTEXT","conditions":results,
            "paired_model_deltas":deltas,"paired_cohort_deltas":cohort_deltas,"factorial_interactions":interactions,
            "cohorts":[{"condition":k,"repeat":r,**v} for (k,r),v in cohort.items()]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args(argv)
    design=json.loads(DESIGN.read_text(encoding="utf-8"))
    archive,logs=[],[]
    for phase in ("A","B","C"):
        base=a.raw/phase
        archive.extend(load_rows(base/"calibration.jsonl.gz"))
        logs.extend(map(json.loads,(base/"run_logs.jsonl").read_text(encoding="utf-8").splitlines()))
    for row in archive:
        validate(row["profile"])
    a.out.mkdir(parents=True,exist_ok=True)
    write_json(a.out/"condition_stats.json",summaries(archive,logs))
    write_json(a.out/"matched_contrasts.json",paired_contrasts(archive,design))
    demand=demand_calibration(archive,design)
    write_json(a.out/"resource_demand.json",demand)
    write_json(a.out/"demand_error_summary.json",demand_error_summary(demand))
    counts={}
    for phase in ("A","B","C"):
        events=[x for x in logs if x["trial"]["experiment"]==phase]
        counts[phase]={"attempted":len(events),"statuses":dict(Counter(x["status"] for x in events)),
                       "outcomes":dict(Counter(outcome(x) for x in events))}
    write_json(a.out/"outcomes.json",counts)
    with gzip.open(a.out/"h25_adapter_solo_projection.jsonl.gz","wt",encoding="utf-8",newline="\n") as f:
        for row in archive:
            if row["trial"]["experiment"]=="A":
                f.write(json.dumps(row["profile"],separators=(",",":"),allow_nan=False)+"\n")
    supplement=a.raw/"C-shared-context"/"cohorts.jsonl"
    if supplement.is_file():
        write_json(a.out/"shared_context_stats.json",shared_context_summary(supplement))
    print(f"Analyzed {len(archive)} measured primary profiles and {len(logs)} primary attempts")


if __name__=="__main__":
    main()
