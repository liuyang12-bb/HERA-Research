"""Pinned Rubick MorphlingPolicy calls and explicit execution-state projection."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

from adapters.observations import measured
from benchmark.fixture import ROOT

RUBICK_SHA = "80e85248c65c1ae231e2cf8bbfe0918b7af45c98"
SCHED = ROOT / "upstream" / "rubick" / "sched"
POLICY_FILE = "upstream/rubick/sched/morphling_sched/policy/morphling.py"
NATIVE_KEYS = ("gpu", "cpu", "mem", "exec_plan")


def official_module(name):
    sys.path.insert(0, str(SCHED))
    try:
        module = import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(SCHED.resolve()):
            raise RuntimeError(f"Import collision: {name} is not from the pinned Rubick checkout")
        return module
    finally:
        sys.path.remove(str(SCHED))


def job_info(job_module, model_name, matrix, base_tpt, *, age=0, batch=64, steps=0,
             throughput=0, restarts=0):
    job = job_module.JobInfo(model_name=model_name, local_bsz=batch, res_matrix=matrix,
                             origin_tpt=base_tpt, steps=steps, throughput=throughput,
                             restarts=restarts, job_gpu_demand=1, preemptible=False)
    job.is_sla, job.sla_perf, job.gpu_demand = False, 0, 1
    job.age = age
    return job


def add_padding(job_module, nodes):
    """The ordinary upstream node scan has fixed indices 0 through 7."""
    if set(nodes) - set(range(8)):
        raise ValueError("Rubick ordinary adapter supports node indices 0 through 7")
    empty = {"gpu": 0, "cpu": 0, "mem": 0, "intra_bandwidth": 0, "inter_bandwidth": 0}
    return {i: nodes.get(i) or job_module.NodeInfo(empty.copy(), False) for i in range(8)}


def feedback(accepted, cpu_unit, ram_unit, *, plan_key="plan"):
    """Create fresh native list accounting from actual active ledger-backed allocations."""
    previous = {key: {} for key in NATIVE_KEYS}
    for key, row in accepted.items():
        cpu, ram = row["cpu_m"], row["host_ram_bytes"]
        if cpu % cpu_unit or ram % ram_unit:
            raise ValueError("Inexact conversion to Rubick accounting units")
        node = row["native_node"]
        previous["gpu"][key] = [node] * row["gpu_count"]
        previous["cpu"][key] = [node] * (cpu // cpu_unit)
        previous["mem"][key] = [node] * (ram // ram_unit)
        previous["exec_plan"][key] = (row[plan_key],)
    return previous


def projected_matrix(offers, batch, *, single_gpu_view=False):
    """One predeclared plan per GPU count, in Rubick's ordinary [g][1][0] slice."""
    required = {1} if single_gpu_view else {1, 2}
    if set(offers) != required:
        raise ValueError(f"Rubick projection requires exact GPU rows {sorted(required)}")
    cells = {0: [0.0, (), {"gpu": 0}]}
    for count, row in offers.items():
        cells[count] = [batch / row["step_s"], (row["id"],),
                        {"gpu": count, "cpu": 1, "bandwidth": 0}]
    # Native slope probes need g+1 even at the largest executable shape.
    # Keep the executable shape's metadata, including its actual GPU count.
    largest = max(required)
    matrix = {count: {1: {0: cells[min(count, largest)]}} for count in range(9)}
    # A zero-GPU pending job can reach the donor slope query at g - 1.
    # Rubick's default PerformanceModel initializes this sentinel itself.
    matrix[-1] = {1: {0: [-1, None, None]}}
    return matrix


class RubickPolicy:
    def __init__(self):
        self.model = official_module("morphling_sched.policy.morphling")
        self.job_module = official_module("job_info")
        self.policy = self.model.MorphlingPolicy()

    def optimize(self, jobs, nodes, previous):
        proposal, clocks = measured(self.policy.optimize, jobs, nodes, previous)
        row, auxiliary = proposal
        info = {"official_function": "MorphlingPolicy.optimize", "upstream_sha": RUBICK_SHA,
                "source_file": POLICY_FILE,
                "source_file_sha256": sha256((ROOT / POLICY_FILE).read_bytes()).hexdigest(), "input_previous": deepcopy(previous),
                "native_proposal": deepcopy(row), "auxiliary": auxiliary,
                "input_jobs": {key: {"model": job.model_name, "attained_optimizer_steps": job.steps,
                                     "throughput_samples_per_s": job.throughput, "age_s": job.age}
                               for key, job in jobs.items()}, **clocks}
        return row, info

    def reconcile(self, active, running):
        """Drop proposed RUNNING state for every job the execution layer did not start."""
        self.policy._status = {key: "RUNNING" if key in running else "PENDING" for key in active}
        self.policy._queue = list(dict.fromkeys(key for key in self.policy._queue if key in active))
        return dict(self.policy._status)


def native_smoke(spec):
    adapter = RubickPolicy()
    if official_module("morphling_sched.profile_forward").CUDA_ENV:
        raise RuntimeError("The smoke must use Rubick's CPU-only analytical model")
    model = official_module("model").MODELS[spec["model"]]
    performance = model.model_solver
    evaluated = []
    for count in (1, 2):
        rate, strategy = performance.get_plan_with_fixed_res(count, 1, 0)
        if rate <= 0:
            raise ValueError("Pinned Rubick model lacks a usable smoke point")
        evaluated.append({"requested_gpus": count, "threads_per_gpu_profile_index": 1,
                          "bandwidth_class": 0, "samples_per_s_before_model_pruning": rate,
                          "strategy_before_model_pruning": strategy,
                          "policy_row": performance.res_matrix[count][1][0]})
    previous = {key: {} for key in NATIVE_KEYS}
    rounds = []
    for tick, count in enumerate(spec["online_gpu_counts"]):
        info = job_info(adapter.job_module, model.model_name, performance.res_matrix,
                        model.orig_tpt, age=tick, batch=model.local_bsz, steps=tick)
        jobs = {"native-vit": info} if tick < 2 else {}
        node = adapter.job_module.NodeInfo({"gpu": count, "cpu": spec["simulator_cpu_units"],
                                            "mem": spec["simulator_memory_units"]}, False)
        previous, row = adapter.optimize(jobs, add_padding(adapter.job_module, {0: node}), previous)
        row.update({"tick": tick, "online_gpus": count,
                    "native_allocated_totals": {key: Counter(node for nodes in previous[key].values()
                                                              for node in nodes)
                                                for key in ("gpu", "cpu", "mem")}})
        rounds.append(row)
    counts = [len(row["native_proposal"]["gpu"].get("native-vit", [])) for row in rounds]
    if counts != [1, 2, 0]:
        raise ValueError(f"Expected native admission, scale-up and retired job cleanup: {counts}")
    return {"source": RUBICK_SHA, "data_class": "MODEL_ESTIMATE", "model": spec["model"],
            "batch": model.local_bsz, "official_profile_function": "PerformanceModel.get_plan_with_fixed_res",
            "evaluated": evaluated, "rounds": rounds, "observed_gpu_counts": counts}
