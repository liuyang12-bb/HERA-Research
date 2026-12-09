"""Run the official Gavel simulator with a public or explicit common matrix."""
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from adapters.arena import upstream_directory
from adapters.base import SchedulerAdapter
from adapters.observations import measured, transitions
from benchmark.fixture import ROOT
from benchmark.metrics.reservation import validate_allocation


class GavelAdapter(SchedulerAdapter):
    system = "gavel"
    modes = ("native", "common")

    def _run(self):
        native = ROOT / "upstream" / "gavel" / "scheduler"
        with TemporaryDirectory(prefix="hera-gavel-") as directory, upstream_directory(native):
            scratch = Path(directory)
            self._generate_stubs(native, scratch)
            sys.path.insert(0, str(scratch))
            try:
                return self._replay(scratch)
            finally:
                sys.path.remove(str(scratch))

    @staticmethod
    def _generate_stubs(native, scratch):
        from grpc_tools import protoc
        root = native / "runtime" / "protobuf"
        args = ["protoc", f"-I{root}", f"--python_out={scratch}", f"--grpc_python_out={scratch}"]
        if protoc.main(args + [str(path) for path in sorted(root.glob("*.proto"))]):
            raise RuntimeError("Could not generate Gavel's official RPC stubs")

    def _replay(self, scratch):
        import numpy as np
        from job import Job
        from job_id_pair import JobIdPair
        from scheduler import Scheduler
        from utils import get_policy

        cfg = self.config["projections"]["gavel"]
        sku, nodes, cards = self.cluster.homogeneous_shape("gavel")
        random.seed(self.config["seed"])
        np.random.seed(self.config["seed"])
        entries = list(self.projected())
        key_for_id = {JobIdPair(i, None): key for i, (key, _, _) in enumerate(entries)}
        if self.mode == "common":
            matrix = {
                str((p.model.require("gavel", "model"), p.gpu_requirement.require("gavel", "gpu"))):
                {"null": p.performance_evidence.require("gavel", "optimizer step/s")} for _, _, p in entries}
            profile = "benchmark/small.json::projections.common"
            matrix_path = scratch / "throughput.json"
            matrix_path.write_text(json.dumps({sku: matrix}), encoding="utf-8")
        else:
            profile = cfg["performance"]
            matrix_path = ROOT / profile
        wall_cpu = []
        dispatches, rounds, first, previous = [], [], {}, {}
        interval = self.config["gavel_interval_s"]

        class ObservedScheduler(Scheduler):
            def _compute_allocation(self, *args, **kwargs):
                allocation, timing = measured(super()._compute_allocation, *args, **kwargs)
                wall_cpu.append({"at_s": self.get_current_timestamp(), **timing,
                                 "ideal_time_fractions": {key_for_id[job]: shares
                                                          for job, shares in (allocation or {}).items()}})
                return allocation

            def _schedule_jobs_on_workers(self):
                nonlocal previous
                assignments, timing = measured(super()._schedule_jobs_on_workers)
                at = self.get_current_timestamp()
                server_of = {worker: f"n{server}" for server, group in enumerate(
                    self._worker_type_to_worker_id_mapping[sku]) for worker in group}
                current = {key_for_id[job]: {"gpu_sku": sku, "gpu_count": len(workers),
                                            "gpu_ids": [f"w{worker}" for worker in workers],
                                            "nodes": sorted({server_of[worker] for worker in workers})}
                           for job, workers in assignments.items()}
                for key in current:
                    first.setdefault(key, at)
                validate_allocation(current, nodes * cards)
                rounds.append({"at_s": at, "allocations": current, **timing,
                               "transitions": transitions(previous, current)})
                previous = current
                return assignments

            def _get_job_steps_and_finish_times(self, job_id, worker_type):
                steps, end = super()._get_job_steps_and_finish_times(job_id, worker_type)
                dispatches.append({"job_id": key_for_id[job_id], "start_s": self.get_current_timestamp(),
                                   "finish_s": end, "steps": steps[0], "gpu_sku": worker_type,
                                   "throughput": float(self._throughputs[job_id][worker_type]),
                                   "throughput_unit": "training step/s",
                                   "gpu_count": self._jobs[job_id].scale_factor})
                return steps, end

        scheduler = ObservedScheduler(get_policy(cfg["policy"], solver=cfg["solver"]), simulate=True,
                                      throughputs_file=str(matrix_path), seed=self.config["seed"],
                                      time_per_iteration=interval,
                                      max_rounds=self.config["horizon_rounds"]["gavel"])
        jobs = [Job(JobIdPair(i, None), projection.model.require("gavel", "model"),
                    "simulation-only", ".", "--steps", projection.remaining_steps.require(
                        "gavel", "optimizer step" if self.mode == "common" else "training step"),
                    None, scale_factor=projection.gpu_requirement.require("gavel", "gpu"))
                for i, (_, _, projection) in enumerate(entries)]
        scheduler.simulate({sku: nodes * cards}, arrival_times=[entry[1] for entry in entries],
                           jobs=jobs, num_gpus_per_server={sku: cards})
        stop = scheduler.get_current_timestamp()
        completed = {key_for_id[j] for j in scheduler._completed_jobs}
        running = {key_for_id[j] for j in scheduler._running_jobs}
        finals = {key: previous[key] for key in previous if key in running and key not in completed}
        available = sorted(scheduler._available_worker_ids.queue)
        if len(completed) == len(jobs) and set(available) != set(scheduler._worker_ids):
            raise ValueError("Gavel did not return all workers to the available queue")
        by_job = defaultdict(list)
        for chunk in dispatches:
            by_job[chunk["job_id"]].append(chunk)
        rows = [{"job_id": key, "arrival_s": at, "start_s": first.get(key),
                 "completion_s": (scheduler._per_job_latest_timestamps[job.job_id]
                                  if key in completed else None),
                 "native_work": job.total_steps, "native_work_unit": projection.remaining_steps.unit,
                 "dispatch_count": len(by_job[key])}
                for (key, at, projection), job in zip(entries, jobs, strict=True)]
        use = sum(max(0, min(stop, chunk["finish_s"]) - chunk["start_s"]) * chunk["gpu_count"]
                  for chunk in dispatches)
        for row in wall_cpu:
            row["phase"] = "native policy allocation"
        for row in rounds:
            row["phase"] = "native worker assignment"
        all_rounds = sorted([*wall_cpu, *rounds], key=lambda row: (row["at_s"], row["phase"]))
        return self.result_from(
            {"policy": cfg["policy"], "solver": cfg["solver"], "profile": profile,
             "round_s": interval, "native_fairness": {"status": "UNKNOWN", "unit": "ratio",
                                                      "source": "no achieved fairness metric in Gavel"},
             "fairness_objective": "native throughput-aware max-min fairness",
             "native_dispatches": dispatches, "last_simulated_s": stop,
             "native_active_job_ids_at_end": sorted(key_for_id[j] for j in scheduler._jobs),
             "native_available_worker_ids_at_end": available,
             "termination": "COMPLETE" if len(completed) == len(jobs) else "ROUND_LIMIT"},
            rows, all_rounds, finals,
            (use / (stop * nodes * cards) if stop else None,
             "Gavel native micro-task GPU engagement duration / full GPU-time budget through simulator stop"),
            "Gavel Scheduler._compute_allocation and _schedule_jobs_on_workers")
