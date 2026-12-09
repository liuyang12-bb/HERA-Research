"""Observed environment inventory and documented Windows Job hierarchy."""
import argparse
import csv
import ctypes
from ctypes import byref, sizeof, wintypes
from importlib import metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from experiments.hera.h2_4.calibration.limits import WindowsControls, _Accounting, _CPU
from experiments.hera.h2_5.collect import PairJob, write_json
from experiments.hera.h2_5 import workloads


MIB = 2**20
FROZEN = Path(__file__).with_name("frozen.json")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def gpu_inventory():
    fields = "index,uuid,pci.bus_id,name,memory.total,memory.free,driver_version,driver_model.current"
    cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        rows = []
        for index, uuid, bus, sku, total, free, driver, driver_model in csv.reader(io.StringIO(result.stdout),
                                                                                  skipinitialspace=True):
            rows.append(dict(index=int(index), uuid=uuid, pci_bus_id=bus, sku=sku, count=1, driver=driver,
                             driver_model=driver_model, vram_capacity_bytes=int(total)*MIB,
                             vram_free_bytes_before_context=int(free)*MIB))
        return {"devices": rows, "error": None}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"devices": [], "error": type(exc).__name__}


def job_membership(dll, pid=None, handle=None):
    member = wintypes.BOOL()
    dll.GetCurrentProcess.argtypes, dll.GetCurrentProcess.restype = [], wintypes.HANDLE
    dll.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    dll.IsProcessInJob.restype = wintypes.BOOL
    dll.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    dll.OpenProcess.restype = wintypes.HANDLE
    dll.CloseHandle.argtypes, dll.CloseHandle.restype = [wintypes.HANDLE], wintypes.BOOL
    process = dll.GetCurrentProcess() if pid is None else dll.OpenProcess(0x1000, False, pid)
    if not process:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        PairJob.checked(dll.IsProcessInJob(process, handle, byref(member)))
        return bool(member.value)
    finally:
        if pid is not None:
            dll.CloseHandle(process)


class TrainingParent(PairJob):
    """A fresh controller per group, inherited by the launcher and workers."""
    def __init__(self, rate, commit_bytes):
        super().__init__(commit_bytes)
        try:
            self.ambient_member = job_membership(self.dll)
            ambient = _CPU()
            ambient_read = self.ambient_member and self.dll.QueryInformationJobObject(
                None, 15, byref(ambient), sizeof(ambient), None)
            info = _CPU(0x5, rate)
            self.checked(self.dll.SetInformationJobObject(self.handle, 15, byref(info), sizeof(info)))
            cap = self.query(15, _CPU)
            if cap.flags & 0x5 != 0x5 or cap.rate != rate:
                raise RuntimeError("The parent Job CPU hard cap did not read back")
            self.attach_launcher()
            self.control = {"unit": "windows_job_cycle_basis_points", "requested_bp": rate, "readback_bp": cap.rate,
                            "commit_limit_bytes": int(self.read().job_memory_limit),
                            "ambient_job_before_attach": self.ambient_member,
                            "ambient_immediate_cpu_rate": {"flags": int(ambient.flags), "raw_rate": int(ambient.rate)}
                            if ambient_read else None,
                            "basis": "AMBIENT_JOB_CHAIN" if self.ambient_member else "SYSTEM",
                            "scope": "WINDOWS_PARENT_JOB_WITH_LAUNCHER_AND_DESCENDANTS"}
        except BaseException:
            self.close()
            raise

    def query(self, code, cls):
        value = cls()
        self.checked(self.dll.QueryInformationJobObject(self.handle, code, byref(value), sizeof(value), None))
        return value

    def observe(self):
        cpu = self.query(1, _Accounting)
        return {"cpu_seconds": (cpu.user + cpu.kernel)/1e7,
                "job_commit_peak_bytes": self.read().peak_job_memory or None,
                "active_processes": int(cpu.active), "lifetime_processes": int(cpu.processes)}

    def contains(self, pid):
        return job_membership(self.dll, pid, self.handle)


def leaf_control(design, plan):
    requested = design["windows_control"]["plans"][plan]["relative_child_basis_points"]
    return WindowsControls(requested, design["memory_guard"]["child_commit_mib"]*MIB)


def inventory(data=None, *, cuda_check=False):
    import psutil

    gpu = gpu_inventory()
    result = {"platform": platform.platform(), "python": platform.python_version(), "logical_cpu_count": os.cpu_count(),
              "cpu_affinity": sorted(psutil.Process().cpu_affinity()) if hasattr(psutil.Process, "cpu_affinity") else None,
              "total_ram_bytes": psutil.virtual_memory().total, "available_ram_bytes": psutil.virtual_memory().available,
              "packages": {name: installed(name) for name in ("torch", "torchvision", "numpy", "Pillow", "psutil", "jsonschema", "filelock", "networkx", "fsspec", "sympy")},
              "gpu_inventory": gpu, "dataset": workloads.dataset_info(data, "resnet18_cifar") if data else None,
              "control_platform": "WINDOWS_JOB_OBJECT" if sys.platform == "win32" else "UNCONFIGURED",
              "cuda_runtime": None}
    if cuda_check and gpu["devices"] and result["packages"]["torch"]:
        import torch
        try:
            import torchvision
            usable = bool(torch.cuda.is_available())
            result["cuda_runtime"] = {"usable": usable, "device_count": torch.cuda.device_count(),
                                      "build_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                                      "torchvision": str(torchvision.__version__)}
            if usable:
                with torch.cuda.device(0):
                    value = torch.ones(1, device="cuda")
                    torch.cuda.synchronize()
                    free, total = torch.cuda.mem_get_info()
                    props = torch.cuda.get_device_properties(0)
                    result["cuda_runtime"].update(sanity_scalar=float(value.item()), cuda_free_bytes=free,
                                                  cuda_total_bytes=total, device_name=props.name,
                                                  device_uuid=str(getattr(props, "uuid", "")) or None)
        except (RuntimeError, OSError) as exc:
            result["cuda_runtime"] = {"usable": False, "error": type(exc).__name__}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cuda-check", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, inventory(args.data, cuda_check=args.cuda_check))


if __name__ == "__main__":
    main()
