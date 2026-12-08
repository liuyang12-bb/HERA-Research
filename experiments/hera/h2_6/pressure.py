"""Guarded active memory ballast and an optional CPU-only interference process."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep


MIB = 2**20


def wait_for(path, timeout):
    end = perf_counter() + timeout
    while not path.is_file():
        if perf_counter() >= end:
            raise TimeoutError(f"Timed out waiting for {path.name}")
        sleep(.01)


@contextmanager
def active_ballast(mib, minimum_mib, maximum_mib):
    """Limit committed memory, write exactly one nonzero byte in every OS page, and hold it."""
    import psutil
    if not 0 <= mib <= maximum_mib:
        raise ValueError("Ballast requested outside the frozen safety budget")
    available = psutil.virtual_memory().available
    if available - mib*MIB < minimum_mib*MIB:
        raise MemoryError("System available bytes below reserve plus requested active ballast")
    size = mib*MIB
    guard = {"requested_bytes":size,"committed_bytes":size,"page_size_bytes":mmap.PAGESIZE,
             "available_before_bytes":available,"minimum_available_bytes":minimum_mib*MIB}
    if not size:
        yield {**guard,"page_count_written":0,"allocation_seconds":0.0,"page_touch_seconds":0.0,
               "available_after_touch_bytes":available,"resident_bytes":None}
        return
    process = psutil.Process()
    rss0 = process.memory_info().rss
    started = perf_counter()
    with mmap.mmap(-1,size,access=mmap.ACCESS_WRITE) as region:
        allocation = perf_counter()-started
        now = perf_counter()
        pages = (size+mmap.PAGESIZE-1)//mmap.PAGESIZE
        region[::mmap.PAGESIZE] = b"\x01"*pages
        touching = perf_counter()-now
        after = psutil.virtual_memory().available
        if after < minimum_mib*MIB:
            raise MemoryError("System available bytes fell below reserve after touching ballast")
        yield {**guard,"page_count_written":pages,"allocation_seconds":allocation,"page_touch_seconds":touching,
               "available_after_touch_bytes":after,"resident_bytes":None,
               "process_rss_increase_after_touch_bytes":process.memory_info().rss-rss0}


def _spin(stop, block):
    while not stop.is_set():
        sha256(block).digest()


def companion(spec, work):
    import psutil
    process = psutil.Process()
    process.cpu_affinity(spec["affinity"])
    with active_ballast(spec["ram_mib"],spec["minimum_mib"],spec["maximum_mib"]) as ballast:
        (work/"companion.ready").touch()
        wait_for(work/"steady.go",spec["timeout"])
        before = process.cpu_times()
        start = perf_counter()
        stop = Event()
        block = b"HERA-cpu-interference-v1" * 5462
        workers = [Thread(target=_spin,args=(stop,block),daemon=True) for _ in range(spec["cpu_threads"])]
        minimum = psutil.virtual_memory().available
        try:
            for worker in workers:
                worker.start()
            while not (work/"done").is_file():
                available = psutil.virtual_memory().available
                minimum = min(minimum,available)
                if minimum < spec["minimum_mib"]*MIB:
                    (work/"pressure.abort").write_text("AVAILABLE_MEMORY_RESERVE",encoding="ascii")
                    raise MemoryError("System available memory decreased below reserve in interference run")
                if perf_counter()-start > spec["timeout"]:
                    raise TimeoutError("No end marker received")
                sleep(.02)
        finally:
            stop.set()
            for worker in workers:
                worker.join()
        post = process.cpu_times()
        (work/"companion.json").write_text(json.dumps({
            "control":spec,"ballast":ballast,"cpu_seconds":post.user+post.system-before.user-before.system,
            "wall_seconds":perf_counter()-start,"rss_bytes":process.memory_info().rss,
            "min_available_bytes":minimum,"pid_published":False,
        },allow_nan=False),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request",type=Path,required=True)
    args=parser.parse_args()
    companion(json.loads(args.request.read_text(encoding="utf-8")),args.request.parent)


if __name__=="__main__":
    main()
