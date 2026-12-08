"""One bounded forward/backward/optimizer measurement process."""

import argparse
import csv
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter, sleep, time_ns

from experiments.hera.h2_4.calibration.limits import configured_controls
from experiments.hera.h2_4.calibration.trainer import Sampler
from hera.models.workload import identity

from . import workloads
from .profiles import COLLECTOR, SCHEMA_VERSION, bind, metric, stamp, stat, validate


def probe_gpu(index):
    out = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=name,uuid,driver_version,memory.total,memory.free,driver_model.current",
         "--format=csv,noheader,nounits"], capture_output=True,text=True,check=True,timeout=10)
    (name, uuid, driver, total, free, driver_model), = csv.reader(io.StringIO(out.stdout),skipinitialspace=True)
    return {"sku":name,"uuid":uuid,"driver":driver,"vram_capacity_bytes":int(total)*2**20,
            "vram_free_bytes_before_context":int(free)*2**20,"driver_model":driver_model,"count":1}


def wait_for(path, seconds):
    deadline = perf_counter()+seconds
    while not path.is_file():
        if perf_counter() >= deadline:
            raise TimeoutError(f"Timed out before {path.name}")
        sleep(.005)


def one_step(torch, model, batches, optimizer, accumulate, pin, sequence):
    t = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    events, losses = [], []
    pinned = 0
    for _ in range(accumulate):
        x,y = next(batches)
        pinned = max(pinned,sum(item.numel()*item.element_size() for item in (x,y) if item.is_pinned()))
        a,b,c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        x,y = x.to("cuda",non_blocking=pin),y.to("cuda",non_blocking=pin)
        b.record()
        output = model(x)
        loss = (torch.nn.functional.cross_entropy(output.flatten(0,1),y.flatten()) if sequence
                else torch.nn.functional.cross_entropy(output,y))
        (loss/accumulate).backward()
        losses.append(loss.detach())
        c.record()
        events.append((a,b,c))
    before,after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    before.record()
    optimizer.step()
    after.record()
    after.synchronize()
    step_value = torch.stack(losses).mean().item()
    if not isfinite(step_value):
        raise ValueError("Non-finite training loss")
    return {"step_seconds":perf_counter()-t,"loss":step_value,
            "h2d_seconds":sum(a.elapsed_time(b) for a,b,_ in events)/1000,
            "gpu_training_seconds":(sum(b.elapsed_time(c) for _,b,c in events)+before.elapsed_time(after))/1000,
            "pinned_microbatch_bytes":pinned}


def measured_metrics(samples,raw,controls,first,last,warmup,wall,delta,config,torch,cohost):
    def max_sample(key):
        return max((row[key] for row in samples if row[key] is not None),default=None)

    def diff(key):
        return last[key]-first[key] if last[key] is not None and first[key] is not None else None

    scope = last["scope"]
    cpustat = "OS job or delegated cgroup steady-window accounting"
    busy = [point["device_gpu_busy_percent"] for point in samples if point["device_gpu_busy_percent"] is not None]
    alloc = config["allocator_limit_mib"] * 2**20
    return {
        "gpu":{
            "vram_allocated_peak":metric(torch.cuda.max_memory_allocated(),"bytes","TRAINER_CUDA_ALLOCATOR","PyTorch peak allocated"),
            "vram_reserved_peak":metric(torch.cuda.max_memory_reserved(),"bytes","TRAINER_CUDA_ALLOCATOR","PyTorch peak reserved"),
            "busy":metric(stat(busy),"percent","DEVICE","NVML samples for the whole device"),
            "training_stream":metric(stat([x["gpu_training_seconds"] for x in raw]),"seconds_per_optimizer_step","CUDA_STREAM","CUDA forward/backward and optimizer event intervals"),
            "h2d_stream":metric(stat([x["h2d_seconds"] for x in raw]),"seconds_per_optimizer_step","CUDA_STREAM","CUDA H2D event intervals"),
            "allocator_limit":metric(alloc,"bytes","TRAINER_CUDA_ALLOCATOR","Configured PyTorch allocator fraction; other allocations can be outside"),
        },
        "cpu":{
            "quota":metric(controls["cpu_value"],controls["cpu_unit"],scope,"Verified OS control readback"),
            "time":metric(diff("cpu_seconds"),"cpu_seconds",scope,cpustat),
            "sampled_peak":metric(max_sample("interval_cpu_cores"),"cpu_cores","PROCESS_TREE","CPU seconds per sample interval second"),
            "throttled_events":metric(diff("throttled_events"),"events",scope,cpustat),
            "throttled_time":metric(diff("throttled_seconds"),"seconds",scope,cpustat),
            "dataloader_workers":metric(config["workers"],"workers","PLAN","PyTorch DataLoader worker processes"),
        },
        "host_ram":{
            "trainer_rss_peak":metric(max_sample("trainer_rss_bytes"),"bytes","TRAINER","Sampled psutil RSS"),
            "process_tree_rss_peak":metric(max_sample("process_tree_rss_bytes"),"bytes","PROCESS_TREE","Sampled summed RSS; shared pages can be counted repeatedly"),
            "job_commit_peak":metric(last["limit_memory_peak"],"bytes",scope,last["memory_accounting"]),
            "numa":metric(last["numa_bytes"],"bytes",scope,"End-of-window locality statistics"),
            "pinned_input_microbatch_peak":metric(max(x["pinned_microbatch_bytes"] for x in raw),"bytes","OBSERVED_MICROBATCH","Tensor sizes verified using is_pinned"),
            "pinned_total":metric(None,"bytes","PROCESS_TREE","Pinned total including runtime and prefetched buffers"),
            "memory_limit":metric(controls["memory_limit_bytes"],"bytes",scope,controls["memory_kind"]),
            "cohost_commit_peak":metric(None,"bytes","CONCURRENT_PAIR","Parent cohost OS job queried by collector"),
            "cohost_memory_limit":metric(cohost.get("memory_limit_bytes") if cohost else None,"bytes","CONCURRENT_PAIR","Parent cohost OS job readback"),
        },
        "performance":{
            "warmup":metric(warmup,"seconds","TRAINER","Synchronized optimizer warmup steps"),
            "optimizer_step":metric(stat([x["step_seconds"] for x in raw]),"seconds_per_optimizer_step","TRAINER","End to end steady step"),
            "wall":metric(wall,"seconds","TRAINER","Steady elapsed perf_counter window"),
            "parameter_delta_l2":metric(delta,"l2","MODEL_PARAMETER","Norm of measured change in final trainable weight tensor"),
        },
    }


def train(args):
    matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
    config = dict(matrix["configs"][args.config])
    warmup_steps, measured_steps = matrix["warmup_steps"], matrix["measured_steps"]
    if args.phase == "SMOKE":
        config.update({key:matrix["smoke"][key] for key in ("global_batch","microbatch","workers","allocator_limit_mib")})
        warmup_steps, measured_steps = matrix["smoke"]["warmup_steps"], matrix["smoke"]["measured_steps"]
    node = probe_gpu(args.gpu)
    if node["vram_free_bytes_before_context"] < config["allocator_limit_mib"]*2**20:
        raise RuntimeError("Insufficient available VRAM for preregistered PyTorch smoke/profile ceiling")
    phase_file = args.barrier/"outer.json" if args.barrier else None
    if phase_file:
        bootstrap = args.barrier / f"{args.config}.bootstrap.tmp"
        bootstrap.write_text(str(os.getpid()), encoding="ascii")
        bootstrap.replace(args.barrier / f"{args.config}.bootstrap")
        wait_for(phase_file,matrix["run_timeout_seconds"])
    cohost = json.loads(phase_file.read_text(encoding="utf-8")) if phase_file else None
    configured = configured_controls(
        config,{"windows_default_basis_points":4000,"linux_default_millicores":4000},args.run_id,args.cgroup_root)
    import psutil
    process = psutil.Process()
    allowed = sorted(process.cpu_affinity())
    affinity = allowed[:matrix["cpus"]]
    process.cpu_affinity(affinity)
    if sorted(process.cpu_affinity()) != affinity:
        raise RuntimeError("CPU affinity readback mismatch")
    os.environ["CUDA_VISIBLE_DEVICES"] = node["uuid"]
    import numpy as np
    import torch
    import torchvision
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!=node["sku"]:
        raise RuntimeError("Torch CUDA hardware did not match probed GPU identity")
    capacity = int(torch.cuda.get_device_properties(0).total_memory)
    if abs(capacity-node["vram_capacity_bytes"])>2**20:
        raise RuntimeError("CUDA and NVML inventory capacities disagree")
    torch.cuda.set_per_process_memory_fraction(min(.9,config["allocator_limit_mib"]*2**20/capacity))
    torch.manual_seed(matrix["seed"]+args.repeat)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    batch,micro = config["global_batch"],config["microbatch"]
    if min(batch,micro)<1 or batch%micro:
        raise ValueError("Invalid batch accumulation")
    accumulate = batch//micro
    seed = matrix["seed"]+args.repeat
    source_data = workloads.dataset_info(args.data,config["model"])
    count = (warmup_steps+measured_steps)*batch
    is_sequence = config["model"]=="tiny_transformer"
    dataset = workloads.Sequences(count) if is_sequence else workloads.Cifar(args.data,count)
    model = workloads.build_model(config["model"]).to("cuda")
    optimizer = torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0001)
    loader = torch.utils.data.DataLoader(dataset,batch_size=micro,shuffle=False,drop_last=True,
                                         num_workers=config["workers"],pin_memory=config["pin_memory"])
    batches = iter(loader)
    print(f"stage=ready device_verified=1 model={config['model']} phase={args.phase} batch={batch} microbatch={micro} workers={config['workers']}",flush=True)
    warmup_clock = perf_counter()
    for _ in range(warmup_steps):
        one_step(torch,model,batches,optimizer,accumulate,config["pin_memory"],is_sequence)
    warmup = perf_counter()-warmup_clock
    weights = list(model.parameters())[-2]
    reference = weights.detach().clone()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if args.barrier:
        (args.barrier/f"{args.config}.ready").touch()
        wait_for(args.barrier/"steady.go",matrix["run_timeout_seconds"])
    start_stats = configured.observe()
    with Sampler(matrix["sample_interval_seconds"],node["uuid"]) as sampler:
        began_at,start = time_ns(),perf_counter()
        raw = [one_step(torch,model,batches,optimizer,accumulate,config["pin_memory"],is_sequence) for _ in range(measured_steps)]
        wall,end_at = perf_counter()-start,time_ns()
    end_stats = configured.observe()
    delta = torch.linalg.vector_norm(weights.detach()-reference).item()
    observed = measured_metrics(sampler.export(),raw,configured.controls,start_stats,end_stats,warmup,wall,
                                delta,config,torch,cohost)
    row = {
        "schema_version":SCHEMA_VERSION,"data_class":"MEASURED_TRAINING","run_id":args.run_id,
        "repeat_index":args.repeat,"repeat_id":identity("h2.5-repeat",1,args.run_id,args.repeat,seed),
        "seed":seed,"phase":args.phase,"steady_start_unix_ns":began_at,"steady_end_unix_ns":end_at,
        "evidence":{"collector":COLLECTOR,"collector_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
                    "started_at_utc":args.started,"finished_at_utc":stamp()},
        "workload":{"model":config["model"],"workloads_sha256":workloads.sha_file(Path(workloads.__file__)),
                    "dataset":source_data,"sample_order":workloads.SAMPLE_ORDER,"dtype":"float32",
                    "semantics":workloads.SEMANTICS,"optimizer":workloads.OPTIMIZER},
        "device":node,
        "plan":{"name":args.config,"global_batch":batch,"microbatch":micro,"accumulation":accumulate,
                "workers":config["workers"],"pin_memory":config["pin_memory"],
                "allocator_limit_bytes":config["allocator_limit_mib"]*2**20,"controls":configured.controls},
        "environment":{"host_label":args.host_label,"os":platform.system(),"os_version":platform.version(),
                       "cpu_affinity":affinity,"logical_cpus":os.cpu_count(),"host_ram_bytes":psutil.virtual_memory().total,
                       "python":platform.python_version(),"torch":str(torch.__version__),"torchvision":str(torchvision.__version__),
                       "cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),
                       "numpy":np.__version__,"psutil":psutil.__version__,"cohost":cohost},
        "steps":raw,"samples":sampler.export(),"metrics":observed,
    }
    row["binding"] = bind(row).keys()
    validate(row)
    args.out.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                        encoding="utf-8",newline="\n")
    print(f"stage=complete steps={measured_steps} wall={wall:.6f} parameter_delta={delta:.9f}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    for name in ("config","run-id","host-label"):
        parser.add_argument(f"--{name}",required=True)
    parser.add_argument("--phase",choices=("SMOKE","SOLO","CONCURRENT"),required=True)
    parser.add_argument("--repeat",type=int,required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--barrier",type=Path)
    parser.add_argument("--cgroup-root",type=Path)
    parser.add_argument("--gpu",type=int,default=0)
    args = parser.parse_args()
    args.started = stamp()
    train(args)


if __name__ == "__main__":
    main()
