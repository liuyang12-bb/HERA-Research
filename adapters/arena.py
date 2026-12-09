"""Arena's official Simulator and Crius Scheduler in a dedicated native process."""
from collections import defaultdict
from contextlib import contextmanager
import os
import random
import sys

from adapters.base import SchedulerAdapter
from adapters.observations import measured, transitions
from benchmark.fixture import ROOT
from benchmark.metrics.reservation import gpu_ratio


# Native submit_job treats zero as a missing timestamp and falls back to wall time.
NATIVE_CLOCK_ORIGIN_S = 1


@contextmanager
def upstream_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        os.chdir(previous)
        sys.path.remove(str(path))


class ArenaAdapter(SchedulerAdapter):
    system = "arena"
    modes = ("native",)

    def _run(self):
        with upstream_directory(ROOT / "upstream" / "arena"):
            return self._replay()

    def _replay(self):
        import numpy as np
        from job.job import Job, ResourceQuota
        from macro.macro_def import INFEASIBLE_ITER_TIME, SCHEDULING_INTERVAL
        from resources.hardware_specs import NODE_CAPACITY, gpu_specs_suite
        from resources.resource_abs import GPU, Node
        from simulator import Simulator

        cfg = self.config["projections"]["arena"]
        random.seed(self.config["seed"])
        np.random.seed(self.config["seed"])
        sku, count, cards = self.cluster.homogeneous_shape(self.system)
        spec = gpu_specs_suite[sku]
        native_specs = {"max_mem": spec.max_mem, "max_bw": spec.max_bw, "sm_num": spec.sm_sum}
        shape = self.cluster

        class SmallSimulator(Simulator):
            def _construct_cluster(self):
                nodes = {}
                for node in shape.nodes:
                    name = node.node_id.value
                    gpus = [GPU(f"{name}/g{i}", f"{name}/g{i}", sku, name, native_specs)
                            for i in range(cards)]
                    nodes[name] = Node(name, name, "none", cards, gpus)
                return nodes, [sku]

        original_capacity = NODE_CAPACITY[sku]
        NODE_CAPACITY[sku] = cards
        try:
            simulator = SmallSimulator(policy=cfg["policy"], enable_alpa=cfg["enable_alpa"],
                                       sched_with_opt=cfg["sched_with_opt"])
            scheduler = simulator.scheduler
            scheduler.init_timer(NATIVE_CLOCK_ORIGIN_S)
            arrivals = list(self.projected())
            by_tick = defaultdict(list)
            for job_id, arrival, projection in arrivals:
                model = projection.model.require(self.system, "model")
                batch = projection.batch_semantics.require(self.system, "samples/step")
                gpus = projection.gpu_requirement.require(self.system, "gpu")
                local = scheduler._get_best_locality(gpus, sku)
                baseline = scheduler._get_iter_time(model, batch, sku, local, force_opt=True)
                if not 0 < baseline < INFEASIBLE_ITER_TIME:
                    raise ValueError(f"Arena lacks a native initial profile for {model}/{batch}/{sku}/{local}")
                by_tick[arrival].append(Job({
                    "job_id": job_id, "alias": job_id, "sub_time": arrival + NATIVE_CLOCK_ORIGIN_S,
                    "deadline": self.config["max_sim_seconds"] * 2 + NATIVE_CLOCK_ORIGIN_S,
                    "iter_num": projection.remaining_steps.require(self.system, "native iteration"),
                    "resource_quota": ResourceQuota(job_id, gpus, sku), "model_name": model,
                    "batch_size": batch,
                }))
            if any(tick % SCHEDULING_INTERVAL for tick in by_tick):
                raise ValueError("Arena phase requires arrivals on native round boundaries")
            starts, ends, rounds, allocation = {}, {}, [], {}
            native_end = scheduler._end_job
            completed_this_round = []

            def record_end(job):
                native_end(job)
                ends[job.uuid] = scheduler.global_timer - NATIVE_CLOCK_ORIGIN_S
                completed_this_round.append(ends[job.uuid] - (job.sub_time - NATIVE_CLOCK_ORIGIN_S))

            scheduler._end_job = record_end
            for _ in range(self.config["horizon_rounds"]["arena"]):
                at = scheduler.global_timer - NATIVE_CLOCK_ORIGIN_S
                completed_this_round.clear()
                for job in by_tick.get(at, ()):
                    scheduler.submit_job(job, scheduler.global_timer)
                native, timing = measured(scheduler.schedule)
                if native["jct_list"] != completed_this_round or any(jct < 0 for jct in completed_this_round):
                    raise ValueError("Arena native round JCT diverges from its completion events")
                current = {}
                for node_id, status in scheduler.resource_interface.get_crs_table().items():
                    for gpu_id, info in status.items():
                        owner = info["used_job_id"]
                        if owner not in self.jobs:
                            continue
                        entry = current.setdefault(owner, {"gpu_sku": sku, "gpu_count": 0,
                                                          "gpu_ids": [], "nodes": []})
                        entry["gpu_count"] += 1
                        entry["gpu_ids"].append(gpu_id)
                        if node_id not in entry["nodes"]:
                            entry["nodes"].append(node_id)
                for job in scheduler.running_job_queue:
                    if job.uuid in current:
                        starts.setdefault(job.uuid, at)
                        quota = job.resource_quota
                        entry = current[job.uuid]
                        entry["iteration_time"] = {"value": scheduler._get_iter_time(
                            job.model_name, job.batch_size, quota.gpu_type, quota.locality, force_opt=True),
                            "unit": "s/native iteration", "source": cfg["performance"]}
                        entry["locality"] = list(quota.locality)
                rounds.append({"at_s": at, **timing, "allocations": current,
                               "transitions": transitions(allocation, current),
                               "native": {"throughput": {"value": native["thr"], "unit": "samples/s",
                                                         "source": "Arena _get_cluster_perf post-reschedule"},
                                          "queue_times_s": native["queue_time_list"],
                                          "ended_jct_s": native["jct_list"]}})
                allocation = current
                if len(ends) == len(arrivals):
                    break
            jobs = [{"job_id": key, "arrival_s": at, "start_s": starts.get(key),
                     "completion_s": ends.get(key), "native_work": pr.remaining_steps.value,
                     "native_work_unit": pr.remaining_steps.unit,
                     "reschedules": scheduler.resched_num_table.get(key, 0),
                     "native_queue_s": scheduler.queue_time_table.get(key)}
                    for key, at, pr in arrivals]
            # Arena releases a completed job before returning from the native schedule call.
            if set(ends) & allocation.keys():
                raise ValueError("Arena retained a GPU owner for a completed job")
            fully_drained = not allocation and len(ends) == len(jobs)
            returned = rounds[-1]["at_s"] if fully_drained else scheduler.global_timer - NATIVE_CLOCK_ORIGIN_S
            ratio = gpu_ratio(rounds, returned, count * cards)
            return self.result_from(
                {"policy": cfg["policy"], "native_ap": cfg["enable_alpa"],
                 "sched_with_opt": cfg["sched_with_opt"], "round_s": SCHEDULING_INTERVAL,
                 "native_clock_origin_s": NATIVE_CLOCK_ORIGIN_S,
                 "profile": cfg["performance"], "work_semantics": "fixed Arena native iterations",
                 "termination": "COMPLETE" if len(ends) == len(jobs) else "ROUND_LIMIT",
                 "idle_gpu_ids_at_end": [gpu for node in scheduler.resource_interface.node_pool.values()
                                         for gpu in node.gpu_ids
                                         if node.gpu_to_job_table[gpu]["used"] not in self.jobs]},
                jobs, rounds, allocation, (ratio, "Arena GPU owner snapshots integrated over native rounds"),
                "Arena Scheduler.schedule, including completion/progress accounting")
        finally:
            NODE_CAPACITY[sku] = original_capacity


def stock_smoke():
    """One profiled job and two calls using the upstream stock inventory constructor."""
    with upstream_directory(ROOT / "upstream" / "arena"):
        from job.job import Job, ResourceQuota
        from macro.macro_def import SCHEDULING_INTERVAL
        from simulator import Simulator

        simulator = Simulator(policy="crius", enable_alpa=True, sched_with_opt=True)
        scheduler = simulator.scheduler
        scheduler.init_timer(NATIVE_CLOCK_ORIGIN_S)
        inventory = scheduler.resource_interface.get_gtype_num_table()
        scheduler.submit_job(Job({"job_id": "stock-j00", "alias": "stock-j00", "sub_time": NATIVE_CLOCK_ORIGIN_S,
                                  "deadline": 1200 + NATIVE_CLOCK_ORIGIN_S, "iter_num": 4,
                                  "resource_quota": ResourceQuota("stock-j00", 1, "v100"),
                                  "model_name": "bert__760M", "batch_size": 128}), NATIVE_CLOCK_ORIGIN_S)
        observations = []
        for _ in range(2):
            at = scheduler.global_timer - NATIVE_CLOCK_ORIGIN_S
            result, timings = measured(scheduler.schedule)
            observations.append({"at_s": at, **timings, "native_completion_jct_s": result["jct_list"],
                                 "running": [job.alias for job in scheduler.running_job_queue]})
        return {"policy": "crius", "profile": "upstream/arena/database/prof_database.pkl",
                "configuration": "upstream/arena/resources/sim_cluster_spec.json",
                "ap": True, "gpu_inventory": inventory, "round_s": SCHEDULING_INTERVAL,
                "rounds": observations}
