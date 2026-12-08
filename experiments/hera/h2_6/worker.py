"""One independent Windows CUDA calibration process with H2.5-compatible records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import platform
from time import perf_counter,time_ns

from experiments.hera.h2_4.calibration.limits import WindowsControls,_Accounting
from experiments.hera.h2_4.calibration.trainer import Sampler
from experiments.hera.h2_5 import workloads
from experiments.hera.h2_5.profiles import COLLECTOR,SCHEMA_VERSION,bind,stamp,validate
from experiments.hera.h2_5.trainer import measured_metrics
from hera.models.workload import identity

from .pressure import MIB,active_ballast,wait_for


class CpuBatches:
    """Real CIFAR pixels with deterministic CPU preprocessing and bounded worker prefetch."""
    def __init__(self,path,count,micro,workers):
        import numpy as np
        self.array = np.memmap(path,dtype=np.uint8,mode="r",shape=(workloads.CIFAR_ROWS,workloads.RECORD_BYTES))
        self.count,self.micro,self.index = count,micro,0
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.future = self._launch()

    def _prepare(self,i):
        import numpy as np
        from PIL import Image,ImageFilter
        row = self.array[i]
        x = np.moveaxis(row[1:].reshape(3,32,32),0,-1)
        img = Image.fromarray(np.ascontiguousarray(x))
        img = img.resize((448,448),Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.25))
        src = img.resize((32,32),Image.Resampling.LANCZOS)
        a = np.moveaxis(np.asarray(src,dtype=np.float32),-1,0)
        a *= 1/127.5
        a -= 1
        return a,int(row[0])

    def _launch(self):
        begin = self.index
        end = begin+self.micro
        if end > self.count:
            return None
        self.index = end
        work = range(begin,end)
        return self.pool.map(self._prepare,work) if self.pool else map(self._prepare,work)

    def batch(self):
        import numpy as np
        import torch
        items = tuple(self.future)
        self.future = self._launch()
        pixels,labels = zip(*items,strict=True)
        return torch.from_numpy(np.stack(pixels)),torch.tensor(labels,dtype=torch.int64)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)


class HostSampler(Sampler):
    def __init__(self,poll,uuid):
        super().__init__(poll,uuid)
        self.memory_points = []

    def _point(self):
        super()._point()
        m = self.psutil.virtual_memory()
        self.memory_points.append({"available_bytes":m.available,"system_total_bytes":m.total,
                                   "trainer_working_set_bytes":self.main.memory_info().rss})


def _step(torch,model,loader,opt,accum):
    start = perf_counter()
    opt.zero_grad(set_to_none=True)
    events,losses = [],[]
    wait = 0.0
    for _ in range(accum):
        t = perf_counter()
        x,y = loader.batch()
        wait += perf_counter()-t
        a,b,c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        x,y = x.to("cuda"),y.to("cuda")
        b.record()
        loss = torch.nn.functional.cross_entropy(model(x),y)
        (loss/accum).backward()
        losses.append(loss.detach())
        c.record()
        events.append((a,b,c))
    before,after = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    before.record()
    opt.step()
    after.record()
    after.synchronize()
    value = torch.stack(losses).mean().item()
    return {"step_seconds":perf_counter()-start,"loss":value,"loader_wait_seconds":wait,
            "h2d_seconds":sum(a.elapsed_time(b) for a,b,_ in events)/1000,
            "gpu_training_seconds":(sum(b.elapsed_time(c) for _,b,c in events)+before.elapsed_time(after))/1000,
            "pinned_microbatch_bytes":0}


def _profile(trial, design, device, cohost, controls, fields, torch, np, psutil, tv):
    raw = fields["steps"]
    base_steps = [{key:value for key,value in step.items() if key!="loader_wait_seconds"} for step in raw]
    count = design["global_batch"]
    plan = {"name":trial["plan_name"],"global_batch":count,"microbatch":design["microbatch"],
            "accumulation":design["gradient_accumulation"],"workers":trial["workers"],"pin_memory":False,
            "allocator_limit_bytes":design["allocator_guard_mib"]*MIB,"controls":controls.controls}
    seed = design["seed"] + trial["repeat"]
    source_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    # This record deliberately uses the unchanged H2.5 transport and binder.
    row = {"schema_version":SCHEMA_VERSION,"data_class":"MEASURED_TRAINING","run_id":trial["id"],
           "repeat_index":trial["repeat"],"repeat_id":identity("h2.5-repeat",1,trial["id"],trial["repeat"],seed),
           "seed":seed,"phase": "CONCURRENT" if cohost else "SOLO",
           "steady_start_unix_ns":fields["began_unix"],"steady_end_unix_ns":fields["ended_unix"],
           "evidence":{"collector":COLLECTOR,"collector_sha256":source_hash,
                       "started_at_utc":fields["started"],"finished_at_utc":stamp()},
           "workload":{"model":trial["model"],"workloads_sha256":source_hash,
                       "dataset":fields["dataset"],"sample_order":workloads.SAMPLE_ORDER,
                       "dtype":"float32","optimizer":workloads.OPTIMIZER,
                       "semantics":workloads.SEMANTICS+"; H2.6 CPU Pillow bicubic/blur/Lanczos pipeline"},
           "device":device,"plan":plan,
           "environment":{"host_label":trial["host_label"],"os":platform.system(),"os_version":platform.version(),
                          "cpu_affinity":fields["affinity"],"logical_cpus":os.cpu_count(),
                          "host_ram_bytes":psutil.virtual_memory().total,"python":platform.python_version(),
                          "torch":str(torch.__version__),"torchvision":str(tv.__version__),"cuda":torch.version.cuda,
                          "cudnn":torch.backends.cudnn.version(),"numpy":np.__version__,
                          "psutil":psutil.__version__,"cohost":cohost},
           "samples":fields["samples"],"steps":base_steps,
           "metrics":measured_metrics(fields["samples"],base_steps,controls.controls,fields["cpu_before"],
                                      fields["cpu_after"],fields["warmup"],fields["wall"],fields["delta"],
                                      {"workers":trial["workers"],"allocator_limit_mib":design["allocator_guard_mib"]},
                                      torch,cohost)}
    row["metrics"]["cpu"]["dataloader_workers"]["method"]="H2.6 bounded ThreadPool preprocessor workers"
    row["binding"] = bind(row).keys()
    validate(row)
    return row


def trial_task(path):
    import numpy as np
    import psutil

    task = json.loads(path.read_text(encoding="utf-8"))
    trial,design,device,cohost = (task[key] for key in ("trial","design","device","cohost"))
    gate = path.parent
    start = stamp()
    # CPU-only imports happen before the timed window and before the configured job is entered.
    os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
    import torch
    import torchvision
    (gate/"loaded").touch()
    wait_for(gate/"init.go",design["phase_timeout_seconds"])
    controls = WindowsControls(trial["quota_bp"],trial["commit_mib"]*MIB)
    if psutil.virtual_memory().available < design["absolute_emergency_available_mib"]*MIB:
        raise MemoryError("Emergency system reserve already breached at CUDA initialization")
    process = psutil.Process()
    affinity = sorted(process.cpu_affinity())[:design["affinity_logical_cpus"]]
    process.cpu_affinity(affinity)
    if sorted(process.cpu_affinity())!=affinity:
        raise RuntimeError("Process affinity readback mismatch")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!=device["sku"]:
        raise RuntimeError("Torch CUDA failed to bind to the selected physical SKU")
    torch.manual_seed(design["seed"]+trial["repeat"])
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    free,total = torch.cuda.mem_get_info()
    ceiling=design["allocator_guard_mib"]*MIB
    if free < ceiling:
        raise MemoryError("Selected GPU no longer has the guarded allocator budget available")
    torch.cuda.set_per_process_memory_fraction(min(.9,ceiling/total))
    with active_ballast(trial["local_ballast_mib"],design["host_minimum_available_mib"],design["max_ballast_mib"]) as ballast:
        data = workloads.dataset_info(Path(task["data"]),trial["model"])
        need = (design["warmup_steps"]+design["measured_steps"])*design["global_batch"]
        loader = CpuBatches(Path(task["data"])/"train.bin",need,design["microbatch"],trial["workers"])
        try:
            model = workloads.build_model(trial["model"]).to("cuda")
            opt = torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0001)
            at = perf_counter()
            for _ in range(design["warmup_steps"]):
                _step(torch,model,loader,opt,design["gradient_accumulation"])
            warm = perf_counter()-at
            watch = list(model.parameters())[-2]
            original = watch.detach().clone()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            (gate/"ready").touch()
            wait_for(Path(task["steady_gate"]),design["phase_timeout_seconds"])
            cpu_before = controls.observe()
            faults_before = controls._query(1,_Accounting).page_faults
            with HostSampler(design["poll_seconds"],device["uuid"]) as sampler:
                raw = []
                began_unix, t0 = time_ns(),perf_counter()
                for _ in range(design["measured_steps"]):
                    reserve = design["host_minimum_available_mib"] if trial["local_ballast_mib"] else design["absolute_emergency_available_mib"]
                    if psutil.virtual_memory().available<reserve*MIB:
                        raise MemoryError("OS safety reserve reached during measured steps")
                    raw.append(_step(torch,model,loader,opt,design["gradient_accumulation"]))
                wall,end_unix = perf_counter()-t0,time_ns()
            cpu_after = controls.observe()
            faults_after = controls._query(1,_Accounting).page_faults
            delta = torch.linalg.vector_norm(watch.detach()-original).item()
        finally:
            loader.close()
        fields = {"steps":raw,"began_unix":began_unix,"ended_unix":end_unix,"wall":wall,"warmup":warm,
                  "started":start,"dataset":data,"affinity":affinity,"cpu_before":cpu_before,"cpu_after":cpu_after,
                  "samples":sampler.export(),"delta":delta}
        measured = _profile(trial,design,device,cohost,controls,fields,torch,np,psutil,torchvision)
        result = {"source_class":"MEASURED_TRAINING","experiment":trial["experiment"],"condition":trial["condition"],
                  "runtime_state_id":identity("h2.6-runtime-state",1,trial["experiment"],trial["condition"],
                                             sorted(trial.items()),cohost),
                  "trial":trial,"raw_steps":raw,"memory_samples":sampler.memory_points,
                  "page_fault_count_window":int(faults_after)-int(faults_before),
                  "page_fault_scope":"TRAINER_JOB_OS_TOTAL_SOFT_AND_HARD_UNSEPARATED",
                  "ballast":ballast,
                  "gpu_idle_seconds":None,"gpu_idle_reason":"Device-wide utilization sampling does not resolve per-job idle time",
                  "profile":measured}
        (gate/"result.json").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request",type=Path,required=True)
    trial_task(parser.parse_args().request)


if __name__=="__main__":
    main()
