"""Platform controls and accounting for a dedicated training process tree."""

from ctypes import Structure, byref, c_size_t, c_uint32, c_uint64, c_void_p, sizeof, wintypes
import os
from pathlib import Path
import sys


def _values(path):
    if not path.is_file():
        return {}
    return {row.split()[0]: row.split()[1:] for row in path.read_text(encoding="ascii").splitlines()}


class _CPU(Structure):
    _fields_ = [("flags", c_uint32), ("rate", c_uint32)]


class _BasicLimits(Structure):
    _fields_ = [("process_time", c_uint64), ("job_time", c_uint64), ("flags", c_uint32),
                ("minimum_working_set", c_size_t), ("maximum_working_set", c_size_t),
                ("active_process_limit", c_uint32), ("affinity", c_size_t),
                ("priority_class", c_uint32), ("scheduling_class", c_uint32)]


class _IO(Structure):
    _fields_ = [(name, c_uint64) for name in ("reads", "writes", "other", "read_bytes", "written_bytes", "other_bytes")]


class _Extended(Structure):
    _fields_ = [("basic", _BasicLimits), ("io", _IO), ("process_memory_limit", c_size_t),
                ("job_memory_limit", c_size_t), ("peak_process_memory", c_size_t), ("peak_job_memory", c_size_t)]


class _Accounting(Structure):
    _fields_ = [("user", c_uint64), ("kernel", c_uint64), ("period_user", c_uint64), ("period_kernel", c_uint64),
                ("page_faults", c_uint32), ("processes", c_uint32), ("active", c_uint32), ("terminated", c_uint32)]


class WindowsControls:
    def __init__(self, rate, memory_bytes):
        from ctypes import WinDLL, WinError
        self.win_error = WinError
        self.dll = WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            "GetCurrentProcess": ([], wintypes.HANDLE),
            "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            "SetInformationJobObject": ([wintypes.HANDLE, c_uint32, c_void_p, c_uint32], wintypes.BOOL),
            "QueryInformationJobObject": ([wintypes.HANDLE, c_uint32, c_void_p, c_uint32, c_void_p], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.dll, name)
            fn.argtypes, fn.restype = args, result
        self.job = self.dll.CreateJobObjectW(None, None)
        if not self.job:
            raise self.win_error()
        try:
            self._set(15, _CPU(0x1 | 0x4, rate))
            if memory_bytes is not None:
                entry = _Extended()
                entry.basic.flags = 0x200
                entry.job_memory_limit = memory_bytes
                self._set(9, entry)
            if not self.dll.AssignProcessToJobObject(self.job, self.dll.GetCurrentProcess()):
                raise self.win_error()
            cap = self._query(15, _CPU)
            if cap.rate != rate or cap.flags & 0x5 != 0x5:
                raise RuntimeError("Windows job CPU hard cap did not read back")
            if memory_bytes is not None and self._query(9, _Extended).job_memory_limit != memory_bytes:
                raise RuntimeError("Windows job memory limit did not read back")
            self.controls = {"cpu_value": cap.rate, "cpu_unit": "windows_job_cycle_basis_points",
                             "memory_limit_bytes": memory_bytes, "memory_kind": "windows_job_commit_limit"}
        except BaseException:
            self.dll.CloseHandle(self.job)
            raise

    def _set(self, code, record):
        if not self.dll.SetInformationJobObject(self.job, code, byref(record), sizeof(record)):
            raise self.win_error()

    def _query(self, code, structure):
        record = structure()
        if not self.dll.QueryInformationJobObject(self.job, code, byref(record), sizeof(record), None):
            raise self.win_error()
        return record

    def observe(self):
        cpu = self._query(1, _Accounting)
        peak = self._query(9, _Extended).peak_job_memory
        return {"cpu_seconds": (cpu.user + cpu.kernel) / 10_000_000, "throttled_events": None,
                "throttled_seconds": None, "limit_memory_peak": peak if peak else None, "numa_bytes": None,
                "scope": "WINDOWS_JOB_OBJECT", "memory_accounting": "Windows job peak committed bytes"}


class LinuxControls:
    def __init__(self, cgroup_root, run_id, millicores, memory_bytes):
        if cgroup_root is None:
            raise RuntimeError("Linux requires --cgroup-root delegated with CPU and memory controllers")
        self.path = Path(cgroup_root).resolve() / run_id
        self.path.mkdir()
        try:
            (self.path / "cpu.max").write_text(f"{millicores * 100} 100000", encoding="ascii")
            if memory_bytes is not None:
                (self.path / "memory.max").write_text(str(memory_bytes), encoding="ascii")
            (self.path / "cgroup.procs").write_text(str(os.getpid()), encoding="ascii")
        except OSError:
            self.path.rmdir()
            raise
        native = (self.path / "cpu.max").read_text(encoding="ascii").split()
        if native != [str(millicores * 100), "100000"]:
            raise RuntimeError("Linux cgroup CPU quota did not read back")
        self.controls = {"cpu_value": millicores, "cpu_unit": "millicores", "memory_limit_bytes": memory_bytes,
                         "memory_kind": "linux_cgroup_memory.max"}

    def observe(self):
        cpu = _values(self.path / "cpu.stat")
        pages = _values(self.path / "memory.numa_stat")
        peak = self.path / "memory.peak"
        return {"cpu_seconds": int(cpu["usage_usec"][0]) / 1e6,
                "throttled_events": int(cpu["nr_throttled"][0]) if "nr_throttled" in cpu else None,
                "throttled_seconds": int(cpu["throttled_usec"][0]) / 1e6 if "throttled_usec" in cpu else None,
                "limit_memory_peak": int(peak.read_text()) if peak.is_file() else None,
                "numa_bytes": {kind: {k: int(v) for k, v in (x.split("=") for x in values)}
                               for kind, values in pages.items() if kind in ("anon", "file", "shmem")} or None,
                "scope": "LINUX_CGROUP_V2", "memory_accounting": "Linux cgroup memory.peak"}


def configured_controls(config, defaults, run_id, cgroup_root):
    limit = config.get("memory_limit_mib")
    capacity = limit * (1 << 20) if limit is not None else None
    if sys.platform == "win32":
        return WindowsControls(config.get("windows_cpu_basis_points", defaults["windows_default_basis_points"]), capacity)
    if sys.platform.startswith("linux"):
        return LinuxControls(cgroup_root, run_id,
                             config.get("linux_cpu_millicores", defaults["linux_default_millicores"]), capacity)
    raise RuntimeError(f"Unsupported resource control platform {sys.platform}")
