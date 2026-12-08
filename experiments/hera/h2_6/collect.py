"""Staged single-GPU CPU/RAM calibration with per-process repetitions and bounded ballast."""

import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter,sleep

from experiments.hera.h2_4.calibration.collect import _stop
from experiments.hera.h2_5.collect import PairJob,sanitized_log,write_json
from experiments.hera.h2_5.trainer import probe_gpu

from .pressure import MIB


DESIGN = Path(__file__).with_name("design.json")
PKG = "experiments.hera.h2_6"


def _make_trial(args,experiment,model,workers,quota,repeat,condition,commit,ballast=0):
    strategy = f"{model}-w{workers}-q{quota}"
    return {"id":f"h26-{experiment}-{condition}-{strategy}-r{repeat}",
            "experiment":experiment,"model":model,"workers":workers,"quota_bp":quota,"repeat":repeat,
            "condition":condition,"commit_mib":commit,"local_ballast_mib":ballast,
            "plan_name":strategy,"host_label":args.host_label}


def specs(args,d):
    rng = random.Random(d["seed"])
    if args.experiment=="A":
        a=d["A"]
        for rep in range(a["repeats"]):
            trial=[_make_trial(args,"A",model,workers,quota,rep,"cpu_sweep",a["job_commit_mib"])
                   for model in d["models"]
                   for workers,quotas in ((a["primary_workers"],a["primary_quota_bp"]),
                                          (a["secondary_workers"],a["secondary_quota_bp"]))
                   for quota in quotas]
            rng.shuffle(trial)
            for row in trial:
                yield [row],None
    elif args.experiment=="B":
        b=d["B"]
        for index in range(b["repeats"]):
            levels=list(b["levels_mib"])
            if index%2: levels.reverse()
            for level in levels:
                yield [_make_trial(args,"B",b["model"],b["workers"],b["quota_bp"],index,
                                   f"ballast-{level}",b["job_commit_mib"],level)],None
    else:
        c=d["C"]
        for rep in range(c["repeats"]):
            exposures=list(c["conditions"])
            rng.shuffle(exposures)
            for condition in exposures:
                yield [_make_trial(args,"C",model,c["workers"],c["quota_bp"],rep,condition["name"],
                                   c["job_commit_mib"]) for model in d["models"]],condition


def process(module,request,log):
    return subprocess.Popen([sys.executable,"-B","-X","utf8","-m",f"{PKG}.{module}","--request",str(request)],
                            stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)


def _wait(predicate, procs, timeout, label, abort=None):
    deadline=perf_counter()+timeout
    while not predicate():
        if abort and abort.is_file():
            raise RuntimeError(abort.read_text(encoding="ascii"))
        if any(proc.poll() not in (None,0) for proc in procs):
            raise RuntimeError(f"Child exited before {label}")
        if perf_counter() >= deadline:
            raise TimeoutError(f"Deadline exceeded before {label}")
        sleep(.015)


def _launch_group(path):
    import psutil
    task=json.loads(path.read_text(encoding="utf-8"))
    d,rows,condition,device = (task[key] for key in ("design","trials","condition","device"))
    work=path.parent
    cohort=work/"steady.go"
    loaded,records,logs=[],[],[]
    error=None
    timeout=d["phase_timeout_seconds"]
    peak=None
    helper=None
    helper_log=work/"companion.log"
    cohost=None

    with ExitStack() as stack:
        parent=None
        if condition:
            parent=PairJob(d["C"]["paired_job_commit_mib"]*MIB)
            stack.callback(parent.close)
            parent.attach_launcher()
            cohost={"id":condition["name"],"configurations":[x["plan_name"] for x in rows],
                    "memory_limit_bytes":parent.read().job_memory_limit,
                    "mode":"SAME_PHYSICAL_GPU_TIMESHARING"}
        try:
            for trial in rows:
                gate=work/trial["id"]
                gate.mkdir()
                request=gate/"request.json"
                write_json(request,{"design":d,"trial":trial,"device":device,"cohost":cohost,"data":task["data"],
                                    "steady_gate":str(cohort if cohost else gate/"steady.go")})
                log=gate/"worker.log"
                proc=process("worker",request,stack.enter_context(log.open("w",encoding="utf-8")))
                loaded.append((trial,gate,log,proc))
            _wait(lambda:all((g/"loaded").is_file() for _,g,_,_ in loaded),[w[3] for w in loaded],timeout,"imports")
            if cohost:
                affinity=sorted(psutil.Process().cpu_affinity())[:d["affinity_logical_cpus"]]
                helper_req=work/"companion-request.json"
                write_json(helper_req,{"affinity":affinity,"ram_mib":condition["ram_mib"],"cpu_threads":condition["cpu_threads"],
                                       "minimum_mib":d["host_minimum_available_mib"] if condition["ram_mib"] else d["absolute_emergency_available_mib"],
                                       "maximum_mib":d["max_ballast_mib"],"timeout":timeout})
                helper=process("pressure",helper_req,stack.enter_context(helper_log.open("w",encoding="utf-8")))
                _wait(lambda:(work/"companion.ready").is_file(),[helper],timeout,"ballast")
                for _,g,_,_ in loaded:
                    (g/"init.go").touch()
                p=[w[3] for w in loaded]
                _wait(lambda:all((g/"ready").is_file() for _,g,_,_ in loaded),p,timeout,"warmup")
                cohort.touch()
                _wait(lambda:all(job.poll() is not None for job in p),p,timeout,"concurrent completion",work/"pressure.abort")
                (work/"done").touch()
                helper.wait(timeout=5)
            else:
                for _,g,_,proc in loaded:
                    (g/"init.go").touch()
                    _wait(lambda:(g/"ready").is_file(),[proc],timeout,"solo warmup")
                    (g/"steady.go").touch()
                    _wait(lambda:proc.poll() is not None,[proc],timeout,"solo completion")
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            error=f"{type(exc).__name__}: {exc}"
        finally:
            if helper:
                (work/"done").touch()
                try:
                    helper.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    _stop(helper)
            for *_,proc in loaded:
                _stop(proc)
            peak=parent.read().peak_job_memory if parent else None
        companion_path=work/"companion.json"
        helper_data=json.loads(companion_path.read_text(encoding="utf-8")) if companion_path.is_file() else None
        verified = not cohost or (
            helper_data is not None and helper.returncode==0 and helper_data["wall_seconds"]>0
            and (not condition["cpu_threads"] or helper_data["cpu_seconds"]>0)
            and (not condition["ram_mib"] or
                 helper_data["ballast"]["page_count_written"]*helper_data["ballast"]["page_size_bytes"]
                 ==condition["ram_mib"]*MIB)
        )
        for trial,g,log,proc in loaded:
            target=g/"result.json"
            status="FAILED"
            if proc.returncode==0 and target.is_file():
                record=json.loads(target.read_text(encoding="utf-8"))
                record["cohost_peak_commit_bytes"]=peak
                record["companion"]=helper_data
                record["exposure_verified"]=verified
                record["supervisor_bundle_size"]=len(rows)
                if cohost:
                    from experiments.hera.h2_5.profiles import metric
                    record["profile"]["metrics"]["host_ram"]["cohost_commit_peak"]=metric(
                        peak,"bytes","CONCURRENT_PAIR","Parent Windows Job peak commitment")
                records.append(record)
                status="COMPLETE" if verified else "EXPOSURE_UNVERIFIED"
            logs.append({"trial":trial,"status":status,"return_code":proc.returncode,"collector_failure":error,
                         "worker_output":sanitized_log(log,work),"cohost_limit":cohost,
                         "cohost_peak_commit_bytes":peak,"pressure_companion":helper_data,
                         "pressure_worker_output":sanitized_log(helper_log,work) if helper_log.is_file() else None})
    write_json(work/"response.json",{"records":records,"logs":logs})


def launch(args,d,device,rows,condition,work):
    request=work/"group.json"
    write_json(request,{"design":d,"trials":rows,"condition":condition,"device":device,
                        "data":str(args.data.resolve())})
    logpath=work/"supervisor.log"
    with logpath.open("w",encoding="utf-8") as output:
        proc=process("collect",request,output)
        try:
            proc.wait(timeout=d["phase_timeout_seconds"]*(len(rows)+2))
        except subprocess.TimeoutExpired:
            _stop(proc)
    response=work/"response.json"
    if response.is_file():
        payload=json.loads(response.read_text(encoding="utf-8"))
        return payload["records"],payload["logs"]
    return [],[{"trial":trial,"status":"SUPERVISOR_FAILED","return_code":proc.returncode,
                "worker_output":sanitized_log(logpath,work)} for trial in rows]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--experiment",choices=("A","B","C"))
    parser.add_argument("--host-label",default="win-rtx3060-laptop")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--request",type=Path,help=argparse.SUPPRESS)
    opts=parser.parse_args(argv)
    if opts.request:
        _launch_group(opts.request)
        return
    if not all((opts.data,opts.out,opts.experiment)):
        parser.error("--data, --out and --experiment are required")
    d=json.loads(DESIGN.read_text(encoding="utf-8"))
    device=probe_gpu(0)
    opts.out.mkdir(parents=True,exist_ok=True)
    with (opts.out/"run_logs.jsonl").open("x",encoding="utf-8",newline="\n") as logs, gzip.open(
            opts.out/"calibration.jsonl.gz","xt",encoding="utf-8",newline="\n") as archive, TemporaryDirectory(
            prefix="hera-h26-") as root:
        task=list(specs(opts,d))
        if opts.pilot:
            task=task[:1]
        attempted=complete=0
        offset=0
        while offset<len(task):
            rows,condition=task[offset]
            offset+=1
            if opts.experiment=="A" and not opts.pilot and offset<len(task):
                import psutil
                if psutil.virtual_memory().available>=d["preload_another_min_available_mib"]*MIB:
                    rows=rows+task[offset][0]
                    offset+=1
            work=Path(root)/f"job-{offset:03d}"
            work.mkdir()
            records,events=launch(opts,d,device,rows,condition,work)
            for row in records:
                archive.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            for row in events:
                logs.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            archive.flush()
            logs.flush()
            attempted+=len(rows)
            complete+=sum(row["status"]=="COMPLETE" for row in events)
            print(f"{opts.experiment} {attempted} attempted, {complete} complete; batch {[r['id'] for r in rows]}",
                  flush=True)
    write_json(opts.out/"status.json",{"data_class":"MEASURED_TRAINING","experiment":opts.experiment,
                                      "attempts":attempted,"completed":complete,"failed":attempted-complete,
                                      "pilot":opts.pilot})
    if complete!=attempted:
        raise SystemExit(1)


if __name__=="__main__":
    main()
