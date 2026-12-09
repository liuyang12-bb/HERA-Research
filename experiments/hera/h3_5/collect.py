"""Isolate each solo or two-device group and release a shared steady barrier."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from experiments.hera.h2_4.calibration.collect import _stop
from experiments.hera.h2_5.collect import sanitized_log, write_json
from experiments.hera.h3_5.environment import FROZEN, MIB, TrainingParent, inventory, job_membership, leaf_control, load
from experiments.hera.h3_5.worker import point, put


WORKER = "experiments.hera.h3_5.worker"
COLLECTOR = "experiments.hera.h3_5.collect"


def group_plan(design, devices):
    good = [d for d in devices if d["vram_free_bytes_before_context"] >= design["allocator_guard_mib"]*MIB]
    if not good:
        return []
    first = good[0]
    second = next((d for d in good[1:] if d["uuid"] != first["uuid"] and d["pci_bus_id"] != first["pci_bus_id"]
                   and d["sku"] == first["sku"] and d["vram_capacity_bytes"] == first["vram_capacity_bytes"]
                   and d["driver"] == first["driver"]), None)
    admission = design["groups"]["two_comparable_gpus" if second else "one_gpu"]
    rows = []
    for repeat, (seed, order) in enumerate(zip(design["seeds"], design["groups"]["solo_orders_by_repeat"], strict=True)):
        for mode in (*order, "cpu-lean-pair"):
            if mode not in admission:
                continue
            plan = mode.removesuffix("-pair").removesuffix("-solo")
            bound = (first, second) if mode.endswith("-pair") else (first,)
            rows.append({"group_id": f"{mode}-r{repeat}", "condition": mode, "repeat": repeat, "seed": seed,
                         "scope": "DUAL_DISTINCT_GPU" if len(bound)==2 else "SOLO",
                         "workers": [{"worker_id": f"w{i}", "plan_name": plan, "device": d} for i, d in enumerate(bound)]})
    if len(rows)>design["groups"]["max_groups"]:
        raise ValueError("Frozen group bound exceeded")
    return rows


def shared_overlap(workers):
    if len(workers)!=2:
        return None
    starts = [w["phases"]["steady_start"]["monotonic_ns"] for w in workers]
    ends = [w["phases"]["steady_end"]["monotonic_ns"] for w in workers]
    return {"start_skew_s": (max(starts)-min(starts))/1e9,
            "overlap_s": max(0, min(ends)-max(starts))/1e9,
            "union_s": (max(ends)-min(starts))/1e9,
            "finishes_relative_to_first_start_s": [(end-min(starts))/1e9 for end in ends]}


def coordinate(task, directory):
    """Run in a dedicated supervisor so membership and accounting apply to descendants."""
    import psutil

    design, group = task["design"], task["group"]
    memory = design["memory_guard"]
    timeout = design["timeout_seconds"]
    timeout_at = perf_counter()+timeout
    preflight = point()
    available = psutil.virtual_memory().available
    floor = memory["before_pair_mib"] if len(group["workers"])==2 and not task.get("probe_only") else memory["before_group_mib"]
    result = {**{key: group[key] for key in ("group_id", "condition", "repeat", "seed", "scope")},
              "source_class": "CPU_CONTROL_FUNCTIONAL_TEST" if task.get("probe_only") else "MEASURED_TRAINING",
              "status": "FAILED", "preflight": preflight, "available_before_bytes": available,
              "barrier_release": None, "parent_control": None, "parent_samples": [],
              "workers": [], "attempts": [], "error": None}
    if available < floor*MIB:
        result.update(status="SAFETY_ABORT", error="Insufficient available Host RAM before starting the group")
        return result
    procs = []
    initialized = {}
    start = directory/"steady.go"
    with ExitStack() as stack:
        try:
            parent = TrainingParent(design["windows_control"]["parent_basis_points"], memory["parent_commit_mib"]*MIB)
            stack.callback(parent.close)
            result["parent_control"] = parent.control
            allowed = sorted(psutil.Process().cpu_affinity())
            affinity = allowed[:design["logical_cpu_count"]]
            if len(affinity)!=design["logical_cpu_count"]:
                raise RuntimeError("Frozen CPU affinity size is not available")
            for spec in group["workers"]:
                gate = directory/spec["worker_id"]
                gate.mkdir()
                request = {**{k: v for k, v in task.items() if k!="group"}, **spec,
                           **{k: group[k] for k in ("repeat", "seed", "scope", "group_id")},
                           "affinity": affinity, "parent_control": parent.control, "start_path": str(start)}
                write_json(gate/"request.json", request)
                log = gate/"worker.log"
                module = COLLECTOR if task.get("probe_only") else WORKER
                argv = [sys.executable, "-B", "-X", "utf8", "-m", module, "--request", str(gate/"request.json")]
                if task.get("probe_only"):
                    argv.append("--probe-leaf")
                process = subprocess.Popen(argv, stdout=stack.enter_context(log.open("w", encoding="utf-8")),
                                           stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
                procs.append((spec, gate, log, process))
                if not parent.contains(process.pid):
                    raise RuntimeError("Worker did not inherit the shared parent Job")
            before = None
            while True:
                available = psutil.virtual_memory().available
                result["parent_samples"].append({"at": point(), "system_available_bytes": available, **parent.observe()})
                if any(proc.poll() not in (None, 0) for _, _, _, proc in procs):
                    raise RuntimeError("A worker exited with a failure")
                if all(proc.poll() == 0 for _, _, _, proc in procs):
                    break
                if available < memory["absolute_emergency_mib"]*MIB:
                    raise MemoryError("Absolute Host memory protection triggered in supervisor")
                if perf_counter()>=timeout_at:
                    raise TimeoutError("Training group exceeded its fixed safety deadline")
                if result["barrier_release"] is None and all((g/"ready.json").is_file() for _, g, _, _ in procs):
                    initialized = {spec["worker_id"]: load(g/"ready.json") for spec, g, _, _ in procs}
                    for spec in group["workers"]:
                        ready = initialized[spec["worker_id"]]
                        desired = design["windows_control"]["plans"][spec["plan_name"]]["relative_child_basis_points"]
                        if (ready["affinity"] != affinity or ready["child_control"]["cpu_value"] != desired or
                                ready["gpu_uuid"] != spec["device"]["uuid"]):
                            raise RuntimeError("Worker readiness did not match requested binding and quotas")
                    before = parent.observe()
                    stamp = point()
                    put(start, stamp)
                    result["barrier_release"] = stamp
                sleep(design["poll_seconds"])
            after = parent.observe()
            result["parent_at_barrier"] = before
            result["parent_after_exit"] = after
            result["parent_cpu_seconds_after_barrier_until_exit"] = after["cpu_seconds"]-before["cpu_seconds"] if before else None
            result["parent_job_commit_peak_bytes"] = after["job_commit_peak_bytes"]
            result["workers"] = [load(g/"result.json") for _, g, _, _ in procs]
            result["overlap"] = shared_overlap(result["workers"])
            if before is None or (len(procs)==2 and result["overlap"]["overlap_s"]<=0):
                raise RuntimeError("Workers did not complete the synchronized group")
            result["status"] = "COMPLETE"
        except (OSError, RuntimeError, TimeoutError, MemoryError, ValueError) as exc:
            result.update(status="SAFETY_ABORT" if isinstance(exc, MemoryError) else "FAILED",
                          error=f"{type(exc).__name__}: {exc}")
        finally:
            for spec, gate, log, proc in procs:
                _stop(proc)
                failure = gate/"failure.json"
                finished = gate/"result.json"
                result["attempts"].append({"worker_id": spec["worker_id"], "device_uuid": spec["device"]["uuid"],
                                           "return_code": proc.poll(), "ready": initialized.get(spec["worker_id"]),
                                           "stdout": sanitized_log(log, directory),
                                           "failure_trace": load(failure) if failure.is_file() else None,
                                           "partial_success": load(finished) if finished.is_file() and result["status"]!="COMPLETE" else None})
    return result


def probe_leaf(path):
    """Exercise the production barriers and Job readback without calling CUDA."""
    import psutil

    task = load(path)
    leaf = leaf_control(task["design"], task["plan_name"])
    psutil.Process().cpu_affinity(task["affinity"])
    put(path.parent/"ready.json", {"affinity": psutil.Process().cpu_affinity(), "child_control": leaf.controls,
                                 "gpu_uuid": task["device"]["uuid"]})
    from experiments.hera.h2_6.pressure import wait_for
    wait_for(Path(task["start_path"]), task["design"]["timeout_seconds"])
    start = point()
    # A real descendant of this worker confirms that the nested Job covers child accounting.
    child = subprocess.Popen([sys.executable, "-B", "-c", "from time import sleep; sum(range(3000000)); sleep(.4)"],
                             creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        inherited = job_membership(leaf.dll, child.pid, leaf.job)
        if not inherited or child.wait(timeout=15)!=0:
            raise RuntimeError("Probe descendant did not run in the nested Job")
    finally:
        _stop(child)
    put(path.parent/"result.json", {"source_class": "CPU_CONTROL_FUNCTIONAL_TEST",
                                   "phases": {"steady_start": start, "steady_end": point()},
                                   "child_control": leaf.controls, "descendant_in_child_job": inherited,
                                   "accounting": leaf.observe()})


def isolated(task, scratch):
    with TemporaryDirectory(prefix="h35-", dir=scratch) as work:
        work = Path(work)
        request, result, log = (work/f for f in ("group.json", "response.json", "supervisor.log"))
        write_json(request, task)
        cmd = [sys.executable, "-B", "-X", "utf8", "-m", COLLECTOR, "--request", str(request)]
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                proc.wait(task["design"]["timeout_seconds"]+15)
            except subprocess.TimeoutExpired:
                _stop(proc)
        if result.is_file():
            group = load(result)
        else:
            group = {"group_id": task["group"]["group_id"], "condition": task["group"]["condition"],
                     "source_class": "CPU_CONTROL_FUNCTIONAL_TEST" if task.get("probe_only") else "MEASURED_TRAINING",
                     "status": "SUPERVISOR_FAILED", "error": "Supervisor failed before writing results", "workers": []}
        group["supervisor_stdout"] = sanitized_log(log, work)
        group["supervisor_return_code"] = proc.poll()
        return group


def run(args):
    design = load(FROZEN)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.control_probe:
        if sys.platform != "win32":
            raise RuntimeError("The nested Job control probe requires Windows")
        group = {"group_id": "control-probe", "condition": "two-worker-control", "scope": "CPU_FUNCTIONAL_PROBE",
                 "repeat": 0, "seed": design["seeds"][0],
                 "workers": [{"worker_id": f"w{i}", "plan_name": plan, "device": {"uuid": f"functional-slot-{i}"}}
                             for i, plan in enumerate(("normal", "cpu-lean"))]}
        write_json(args.out/"control_probe.json", isolated({"design": design, "group": group, "probe_only": True},
                                                           args.scratch))
        return
    env = inventory(args.data)
    write_json(args.out/"inventory.json", env)
    groups = group_plan(design, env["gpu_inventory"]["devices"])
    if not groups:
        write_json(args.out/"matrix_status.json", {"status": "NO_ELIGIBLE_GPU", "planned_groups": groups})
        return
    if sys.platform != "win32" or not args.data:
        raise RuntimeError("This frozen acquisition needs a Windows Job setup and verified CIFAR data")
    for name in ("torch", "torchvision", "numpy", "pillow"):
        key = "Pillow" if name=="pillow" else name
        if env["packages"][key] != design[name]:
            raise RuntimeError(f"Acquisition lock mismatch for {key}")
    source_paths = ("experiments/hera/h3_5/collect.py", "experiments/hera/h3_5/worker.py",
                    "experiments/hera/h3_5/environment.py", "experiments/hera/h2_6/worker.py",
                    "experiments/hera/h2_5/workloads.py")
    common = {"design": design, "data": str(args.data.resolve()), "dataset": env["dataset"],
              "host_label": args.host_label, "config_sha256": sha256(FROZEN.read_bytes()).hexdigest(),
              "collector_files": {name: sha256(Path(name).read_bytes()).hexdigest() for name in source_paths}}
    write_json(args.out/"matrix_status.json", {"status": "ATTEMPTING", "planned_groups": groups})
    raw = args.out/"raw"
    raw.mkdir()
    outcomes = {}
    for group in groups:
        result = isolated({**common, "group": group}, args.scratch)
        write_json(raw/f"{group['group_id']}.json", result)
        outcomes[group["group_id"]] = result["status"]
        print(group["group_id"], result["status"], flush=True)
    write_json(args.out/"matrix_status.json", {"status": "FINAL", "planned_groups": groups, "outcomes": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--host-label", default="hera-local-windows")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--control-probe", action="store_true")
    parser.add_argument("--probe-leaf", action="store_true")
    args = parser.parse_args()
    if args.probe_leaf:
        probe_leaf(args.request)
    elif args.request:
        write_json(args.request.parent/"response.json", coordinate(load(args.request), args.request.parent))
    elif args.out:
        run(args)
    else:
        parser.error("--out is required for acquisition or control probe")


if __name__ == "__main__":
    main()
