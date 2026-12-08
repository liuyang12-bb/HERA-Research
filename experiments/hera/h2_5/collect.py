"""Staged profiling, with an optional Windows Job Object around a cohost pair."""

import argparse
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter,sleep

from experiments.hera.h2_4.calibration.collect import _stop
from experiments.hera.h2_4.calibration.limits import _Extended
from .profiles import metric, stamp, validate


ROOT = Path(__file__).resolve().parent


class PairJob:
    def __init__(self, memory_limit_bytes):
        self.dll = ctypes.WinDLL("kernel32",use_last_error=True)
        signatures = {
            "CreateJobObjectW":([ctypes.c_void_p,wintypes.LPCWSTR],wintypes.HANDLE),
            "GetCurrentProcess":([],wintypes.HANDLE),
            "AssignProcessToJobObject":([wintypes.HANDLE,wintypes.HANDLE],wintypes.BOOL),
            "SetInformationJobObject":([wintypes.HANDLE,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD],wintypes.BOOL),
            "QueryInformationJobObject":([wintypes.HANDLE,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p],wintypes.BOOL),
            "CloseHandle":([wintypes.HANDLE],wintypes.BOOL),
        }
        for name,(args,result) in signatures.items():
            fn = getattr(self.dll,name)
            fn.argtypes,fn.restype = args,result
        self.handle = self.dll.CreateJobObjectW(None,None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limit = _Extended()
            limit.basic.flags = 0x200
            limit.job_memory_limit = memory_limit_bytes
            self.checked(self.dll.SetInformationJobObject(self.handle,9,ctypes.byref(limit),ctypes.sizeof(limit)))
            if self.read().job_memory_limit!=memory_limit_bytes:
                raise RuntimeError("Parent memory limit readback mismatch")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def checked(result):
        if not result:
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        self.dll.CloseHandle(self.handle)

    def read(self):
        values = _Extended()
        self.checked(self.dll.QueryInformationJobObject(self.handle,9,ctypes.byref(values),ctypes.sizeof(values),None))
        return values

    def attach_launcher(self):
        self.checked(self.dll.AssignProcessToJobObject(self.handle,self.dll.GetCurrentProcess()))


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def child_command(args, config, repeat, run_id, target, barrier):
    command = [sys.executable,"-B","-X","utf8","-m","experiments.hera.h2_5.trainer","--matrix",str(args.matrix),
               "--out",str(target),"--config",config,"--repeat",str(repeat),"--phase",args.mode.upper(),
               "--gpu",str(args.gpu),"--host-label",args.host_label,"--run-id",run_id]
    if args.data:
        command += ["--data",str(args.data)]
    if args.cgroup_root:
        command += ["--cgroup-root",str(args.cgroup_root)]
    if barrier:
        command += ["--barrier",str(barrier)]
    return command


def sanitized_log(path, work):
    value = path.read_text(encoding="utf-8",errors="replace")
    known = {str(Path.home()):"<home>", str(Path.cwd()):"<repository>",str(work):"<temporary>",
             str(Path(sys.executable).parent.parent):"<python-env>"}
    for prefix,replacement in sorted(known.items(),key=lambda item:-len(item[0])):
        value = re.sub(re.escape(prefix),lambda _:replacement,value,flags=re.IGNORECASE if sys.platform=="win32" else 0)
    return value


def _release_bootstrap(launched, barrier, payload):
    import psutil
    for name,_,_,proc in launched:
        pid = int((barrier/f"{name}.bootstrap").read_text(encoding="ascii"))
        allowed = {proc.pid,*[child.pid for child in psutil.Process(proc.pid).children(recursive=True)]}
        if pid not in allowed:
            raise RuntimeError("Reported worker PID is not within its launched process tree")
    tmp = barrier/"outer.tmp"
    write_json(tmp,payload)
    tmp.replace(barrier/"outer.json")


def _launch_nested_group(args,matrix,names,repeat,work,pair,label):
    request,response = work/f"{label}.request.json",work/f"{label}.response.json"
    options = {name:getattr(args,name) for name in ("matrix","data","cgroup_root","mode","gpu","host_label")}
    for name in ("matrix","data","cgroup_root"):
        if options[name] is not None:
            options[name] = str(Path(options[name]).resolve())
    write_json(request,{"options":options,"matrix":matrix,"names":names,"repeat":repeat,"pair":pair})
    command = [sys.executable,"-B","-X","utf8","-m","experiments.hera.h2_5.cohost_worker",
               "--request",str(request),"--response",str(response)]
    log = work/f"{label}.launcher.log"
    with log.open("w",encoding="utf-8") as stdout:
        proc = subprocess.Popen(command,stdout=stdout,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            proc.wait(matrix["run_timeout_seconds"]+20)
        except subprocess.TimeoutExpired:
            _stop(proc)
    if response.is_file() and proc.returncode==0:
        envelope = json.loads(response.read_text(encoding="utf-8"))
        return envelope["profiles"],envelope["logs"]
    return [],[{
        "configuration":name,"phase":"CONCURRENT","run_id":f"{label}-{name}","repeat_index":repeat,
        "status":"LAUNCHER_FAILED","return_code":proc.returncode,"collector_failure":"Inherited cohost launcher failed",
        "worker_output":sanitized_log(log,work),
    } for name in names]


def run_group(args,matrix,names,repeat,work,pair,*,inside_parent=False):
    label = f"{args.mode}-{pair['id'] if pair else names[0]}-r{repeat:02d}"
    if pair and sys.platform=="win32" and not inside_parent:
        return _launch_nested_group(args,matrix,names,repeat,work,pair,label)
    barrier = work/label if pair else None
    if barrier:
        barrier.mkdir()
    rows,logs,launched = [],[],[]
    timed_out = False
    failure = None
    peak = None
    with ExitStack() as stack:
        parent_job = None
        if pair and sys.platform=="win32":
            parent_job = PairJob(pair["cohost_memory_limit_mib"]*2**20)
            stack.callback(parent_job.close)
            parent_job.attach_launcher()
        cohost = {"id":pair["id"],"configurations":names,"memory_limit_bytes":parent_job.read().job_memory_limit
                  if parent_job else None,"mode":"SAME_PHYSICAL_GPU_TIMESHARING"} if pair else None
        deadline = perf_counter()+matrix["run_timeout_seconds"]
        try:
            for name in names:
                run_id = f"{label}-{name}" if pair else label
                target,log = work/f"{run_id}.json",work/f"{run_id}.log"
                stream = stack.enter_context(log.open("w",encoding="utf-8"))
                proc = subprocess.Popen(child_command(args,name,repeat,run_id,target,barrier),
                                        stdout=stream,stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
                launched.append((name,target,log,proc))
            assigned = not barrier
            released = not barrier
            while any(proc.poll() is None for *_,proc in launched):
                if any(proc.poll() not in (None,0) for *_,proc in launched):
                    break
                if not assigned and all((barrier/f"{name}.bootstrap").is_file() for name in names):
                    _release_bootstrap(launched,barrier,cohost)
                    assigned = True
                if not released and assigned and all((barrier/f"{name}.ready").is_file() for name in names):
                    (barrier/"steady.go").touch()
                    released = True
                if perf_counter()>=deadline:
                    timed_out = True
                    break
                sleep(.02)
        except (OSError,RuntimeError) as error:
            failure = str(error)
        finally:
            for *_,proc in launched:
                _stop(proc)
            if parent_job:
                peak = parent_job.read().peak_job_memory or None
        for name,target,log,proc in launched:
            status = "TIMEOUT" if timed_out else "FAILED"
            if proc.returncode==0 and target.is_file() and not failure:
                row = json.loads(target.read_text(encoding="utf-8"))
                if cohost:
                    row["metrics"]["host_ram"]["cohost_commit_peak"] = metric(
                        peak,"bytes","CONCURRENT_PAIR","Parent Windows Job Object peak commitment")
                validate(row)
                rows.append(row)
                status = "COMPLETE"
            logs.append({"configuration":name,"phase":args.mode.upper(),"run_id":target.stem,"repeat_index":repeat,
                         "status":status,"return_code":proc.returncode,"collector_failure":failure,
                         "cohost_control":cohost,"cohost_commit_peak_bytes":peak,
                         "worker_output":sanitized_log(log,work)})
    return rows,logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,default=ROOT/"matrix.json")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=("smoke","solo","concurrent"),required=True)
    parser.add_argument("--only",nargs="+",help="Opt-in configuration names or family prefixes")
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--host-label",required=True)
    parser.add_argument("--cgroup-root",type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,79}",args.host_label):
        raise ValueError("Use a pseudonymous host label")
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    configs = matrix["configs"]
    if matrix["version"]!=1 or any(not re.fullmatch(r"[a-z][a-z0-9-]{0,60}",key) for key in configs):
        raise ValueError("Unsupported matrix version or invalid configuration name")
    if args.mode=="concurrent":
        groups = [(pair["configs"],pair) for pair in matrix["pairs"]]
    else:
        names = list(configs)
        if args.only:
            names = [name for name in names if any(name==item or name.startswith(item+"-") for item in args.only)]
        elif args.mode=="smoke":
            names = [name for name in names if name.endswith("-base")]
        if args.mode=="smoke" and len(names)>2:
            raise ValueError("Use two or fewer smoke configurations per invocation")
        groups = [([name],None) for name in names]
    if not groups:
        raise ValueError("No configurations selected")
    args.out.mkdir(parents=True,exist_ok=True)
    if any((args.out/name).exists() for name in ("profiles.jsonl.gz","run_logs.jsonl","status.json")):
        raise FileExistsError("Select an unused output directory for immutable acquisition")
    count = completed = failed = 0
    repeats = 1 if args.mode=="smoke" else matrix["repeats"]
    with TemporaryDirectory(prefix="hera-h2-5-") as temp, gzip.open(
            args.out/"profiles.jsonl.gz","wt",encoding="utf-8",newline="\n") as profiles, (
            args.out/"run_logs.jsonl").open("w",encoding="utf-8",newline="\n") as logs:
        for repeat in range(repeats):
            order = groups if repeat%2==0 else list(reversed(groups))
            for names,pair in order:
                rows, events = run_group(args,matrix,names,repeat,Path(temp),pair)
                for row in rows:
                    profiles.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                for event in events:
                    logs.write(json.dumps(event,ensure_ascii=False,allow_nan=False)+"\n")
                profiles.flush()
                logs.flush()
                completed += len(rows)
                failed += len(names)-len(rows)
                count += len(names)
                print(f"{args.mode} repeat={repeat} {'+'.join(names)} {len(rows)}/{len(names)} complete",flush=True)
    write_json(args.out/"status.json",{"data_class":"MEASURED_TRAINING","phase":args.mode.upper(),"attempts":count,
                                      "completed":completed,"failed":failed,"ended_utc":stamp()})
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
