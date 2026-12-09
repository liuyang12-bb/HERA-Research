"""Use the official Sia simulator, adaptive policy and application traces."""
from collections import Counter
import random

from adapters.arena import upstream_directory
from adapters.base import SchedulerAdapter
from adapters.observations import measured, transitions
from benchmark.fixture import ROOT
from benchmark.metrics.reservation import gpu_ratio


class SiaAdapter(SchedulerAdapter):
    system = "sia"
    modes = ("native",)

    def _run(self):
        with upstream_directory(ROOT / "upstream" / "sia" / "sia-simulator"):
            return self._replay()

    def _replay(self):
        import cvxpy
        import numpy as np
        import pandas as pd
        import simulator_config
        from cluster import Cluster
        import sia

        # NumPy 1.23's removed np.int alias used by upstream goodput.py.
        if "int" not in vars(np):
            np.int = int
        # pandas 1.x append used by Application.get_throughput for two data frames.
        if "append" not in pd.DataFrame.__dict__:
            pd.DataFrame.append = lambda frame, other, *, ignore_index=False: pd.concat(
                (frame, other), ignore_index=ignore_index)
        cfg = self.config["projections"]["sia"]
        if cfg["solver"] != "CBC" or "CBC" not in cvxpy.installed_solvers():
            raise RuntimeError("The pinned Sia artifact requires the native CBC solver")
        random.seed(self.config["seed"])
        np.random.seed(self.config["seed"])
        simulator_config.sia_solver_num_threads = cfg["solver_threads"]
        simulator_config.sia_solver_verbose = False
        simulator_config.num_parallel_jobs = 1
        sku, num_nodes, cards = self.cluster.homogeneous_shape("sia")
        locality = cfg["cluster"]
        nodes, gpus = {locality: num_nodes}, {locality: cards}
        physical = {locality: simulator_config.cluster_max_physical_nnodes[locality]}
        if sku != "v100" or locality != "azure":
            raise ValueError("Only the documented Sia Azure V100 mapping is supported")
        entries = list(self.projected())
        native_ids = {f"{p.model.require('sia', 'model')}-{key}": key for key, _, p in entries}
        rows = [{"name": f"{p.model.require('sia', 'model')}-{key}", "time": at,
                 "application": p.model.require("sia", "model"),
                 "num_replicas": p.gpu_requirement.require("sia", "gpu"),
                 "batch_size": p.batch_semantics.require("sia", "target samples"),
                 "category": "adaptive"} for key, at, p in entries]
        policy = sia.SiaPolicy()
        shapes = [(1, 1), (1, 2), *((n, n * cards) for n in range(2, num_nodes + 1))]
        if cards != 2 or num_nodes > physical[locality]:
            raise ValueError("This Sia mapping is limited to the two-card small cluster")
        # Upstream's config builder has hard-coded 4/8-card shape tables. Supply
        # the allowed shapes for this inventory before it builds solver matrices.
        original_shapes = sia.CONFIGS_8GPU
        sia.CONFIGS_8GPU = tuple(np.asarray(axis) for axis in zip(*shapes, strict=True))
        try:
            policy.populate_valid_configs(nodes, gpus, physical)
        finally:
            sia.CONFIGS_8GPU = original_shapes

        class ObservedCluster(Cluster):
            def optimize_policy(self):
                result, self.scheduler_timing = measured(super().optimize_policy)
                return result

        cluster = ObservedCluster(pd.DataFrame(rows), policy, nodes, gpus, physical)
        starts, rounds, previous = {}, [], {}
        first_arrival = min(row["time"] for row in rows)
        interval = self.config["sia_interval_s"]
        for _ in range(self.config["horizon_rounds"]["sia"]):
            before_epoch = {job.name: (job.progress, job.completion_time) for job in cluster.jobs}
            cluster.step(interval)
            at = cluster.current_time
            occupancies = Counter()
            current, progress = {}, {}
            for job in cluster.jobs:
                key = native_ids[job.name]
                old, ended = before_epoch[job.name]
                stop = job.completion_time if job.completion_time is not None else at
                elapsed = stop - max(at - interval, job.submission_time)
                if ended is None and elapsed > 0 and key in previous:
                    progress[key] = (float(job.progress) - float(old)) / elapsed
                cluster_name, placement = cluster.allocations.get(job.name, (None, ()))
                if cluster_name is None or len(placement) == 0 or job.completion_time is not None:
                    continue
                ids = [int(node) for node in placement]
                occupancies.update(ids)
                current[key] = {"gpu_sku": sku, "gpu_count": len(ids),
                                     "nodes": sorted({f"n{node}" for node in ids}),
                                     "per_node": {f"n{node}": count for node, count in Counter(ids).items()}}
                starts.setdefault(key, at)
            if any(not 0 <= node < num_nodes or usage > cards for node, usage in occupancies.items()):
                raise ValueError("Sia node allocation exceeds fixture capacity")
            log = cluster.logs[-1]
            rounds.append({"at_s": at, **cluster.scheduler_timing, "allocations": current,
                           "transitions": transitions(previous, current),
                           "native": {"observed_progress_rate": progress,
                                      "rate_unit": "native progress units/s",
                                      "progress_source": "Sia Job.progress difference per elapsed interval",
                                      "jobs": [{**item, "n_avg": float(item["n_avg"])
                                                if np.isfinite(item["n_avg"]) else None}
                                               for item in log["submitted_jobs"]],
                                      "rescale_events": cluster.rescale_events[-1],
                                      "migrate_events": cluster.migrate_events[-1]}})
            previous = current
            if cluster.all_complete():
                break
        jobs = [{"job_id": native_ids[job.name], "native_job_id": job.name,
                 "arrival_s": job.submission_time, "start_s": starts.get(native_ids[job.name]),
                 "completion_s": job.completion_time, "native_work": job.epoch,
                 "native_work_unit": "application epochs attained", "native_progress": job.progress,
                 "restarts": job.num_restarts, "migrations": job.num_migrations}
                for job in cluster.jobs]
        active_jobs = sorted(native_ids[key] for key in cluster.get_job_infos())
        assert not set(previous) - set(active_jobs)
        return self.result_from(
            {"policy": "SiaPolicy", "solver": "CBC", "solver_threads": cfg["solver_threads"],
             "profile": cfg["performance"], "work_semantics": "native application stopping rule",
             "adaptive_minibatch": True, "round_s": interval, "first_arrival_s": first_arrival,
             "native_cluster_alias": locality, "allowed_node_gpu_shapes": shapes,
             "native_active_job_ids_at_end": active_jobs,
             "termination": "COMPLETE" if cluster.all_complete() else "ROUND_LIMIT"},
            jobs, rounds, previous, (gpu_ratio(rounds, cluster.current_time, num_nodes * cards),
                                     "Sia GPU allocation held over native scheduling rounds, through final boundary"),
            "Sia Cluster.optimize_policy including adapter-independent placement application")
