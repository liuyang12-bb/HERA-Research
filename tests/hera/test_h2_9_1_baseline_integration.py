"""Regression tests for evidence isolation and the episode adapter contract."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adapters.base import SchedulerAdapter
from benchmark.evidence import Evidence, Field, unknown
from benchmark.fixture import load
from benchmark.metrics import summarize
from benchmark.metrics.reservation import gpu_ratio
from benchmark.run import omit_host_clock, run_case


class EpisodeAdapter(SchedulerAdapter):
    system = "hera"
    modes = ("common",)

    def _run(self):
        rows = [{"job_id": key, "arrival_s": at, "start_s": at,
                 "completion_s": at + 8 if index == 0 else None}
                for index, (key, at, _) in enumerate(self.projected())]
        return self.result_from({"termination": "SAFETY_LIMIT"}, rows, [],
                                {rows[1]["job_id"]: {"gpu_count": 1}}, (None, "fixture"),
                                "fixture")


class BaselineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.config, self.cluster, self.jobs = load()

    def test_small_envelope_and_native_work_are_distinct(self):
        self.assertEqual(self.cluster.homogeneous_shape("sia"), ("v100", 4, 2))
        self.assertEqual(len(self.jobs), 12)
        for job in self.jobs:
            arena = job.project("arena", "native")
            sia = job.project("sia", "native")
            gavel = job.project("gavel", "common")
            hera = job.project("hera", "common")
            self.assertIsNone(sia.remaining_steps.value)
            self.assertEqual(sia.remaining_steps.evidence_status, Evidence.UNKNOWN)
            self.assertEqual(arena.remaining_steps.unit, "native iteration")
            self.assertEqual(arena.remaining_steps.value, gavel.remaining_steps.value)
            self.assertEqual(gavel, hera)

    def test_no_unsupported_common_project_or_host_quota(self):
        for system in ("arena", "sia"):
            with self.assertRaisesRegex(ValueError, "no verified projection"):
                self.jobs[0].project(system, "common")
        node = self.cluster.nodes[0]
        with self.assertRaises(ValueError):
            node.host_ram.require("gavel", "bytes")
        with self.assertRaises(ValueError):
            node.host_ram.require("hera", "millicores")
        with self.assertRaises(ValueError):
            unknown("bytes/s", "no PCIe capacity").require("hera", "bytes/s")
        with self.assertRaises(ValueError):
            Field(0, "bytes", "missing cap", Evidence.UNKNOWN)

    def test_episode_lifecycle_preserves_incomplete_and_never_double_releases(self):
        adapter = EpisodeAdapter()
        with self.assertRaises(RuntimeError):
            adapter.submit_job(self.jobs[0])
        adapter.initialize_cluster(self.cluster, self.config, "common")
        for job in self.jobs[:2]:
            adapter.submit_job(job)
        with self.assertRaises(ValueError):
            adapter.submit_job(self.jobs[0])
        result = adapter.schedule()
        self.assertEqual(result.metrics["completed_jobs"].value, 1)
        self.assertIsNone(result.metrics["mean_jct"].value)
        self.assertEqual(result.metrics["makespan"].evidence_status, Evidence.UNKNOWN)
        self.assertEqual(result.jobs[0]["jct_s"], 8)
        self.assertEqual(adapter.get_allocation(), {"j01": {"gpu_count": 1}})
        self.assertTrue(adapter.release_job("j00"))
        self.assertFalse(adapter.release_job("j00"))
        self.assertFalse(adapter.release_job("j01"))
        with self.assertRaises(RuntimeError):
            adapter.schedule()

    def test_metric_provenance_nearest_rank_and_reservation(self):
        jobs = [{"job_id": f"j{i}", "arrival_s": 0, "start_s": 0, "completion_s": i}
                for i in range(1, 5)]
        reservations = {"gpu": (0.5, "gpu/second ratio"), "cpu": (None, "unsupported"),
                        "ram": (None, "unsupported")}
        result = summarize("arena", jobs, [{"scheduler_wall_ns": 5, "scheduler_cpu_ns": 4}],
                           reservations, "policy routine")
        self.assertEqual([result[k].value for k in ("mean_jct", "p50_jct", "p95_jct", "p99_jct")],
                         [2.5, 2, 4, 4])
        self.assertEqual(result["cpu_reservation"].evidence_status, Evidence.UNKNOWN)
        self.assertEqual(result["scheduler_wall_time"].evidence_status, Evidence.MEASURED)

    def test_gpu_integral_checks_ownership_and_capacity(self):
        a = {"gpu_count": 1, "gpu_ids": ["0"]}
        self.assertEqual(gpu_ratio([{"at_s": 2, "allocations": {"a": a}},
                                    {"at_s": 8, "allocations": {}}], 10, 2), 0.3)
        with self.assertRaises(ValueError):
            gpu_ratio([{"at_s": 0, "allocations": {"a": a, "b": a}}], 1, 2)
        with self.assertRaises(ValueError):
            gpu_ratio([{"at_s": 0, "allocations": {"a": {"gpu_count": 3}}}], 1, 2)

    def test_repetition_excludes_only_timers(self):
        raw = {"rounds": [{"scheduler_wall_ns": 10, "ranking_ns": 1, "at_s": 5}],
               "metrics": {"scheduler_cpu_time": {"value": 8}, "makespan": {"value": 100}}}
        self.assertEqual(omit_host_clock(raw), {"rounds": [{"at_s": 5}],
                                               "metrics": {"makespan": {"value": 100}}})

    def test_hera_adapter_common_profile_releases_resources(self):
        from benchmark.fixture import DEFAULT_CONFIG
        with TemporaryDirectory() as work:
            out = Path(work) / "hera.json"
            run_case("hera-common", DEFAULT_CONFIG, out, budget_mode="deterministic_replay")
            result = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["metrics"]["completed_jobs"]["value"], 12)
        self.assertEqual(result["metadata"]["nonzero_resource_claims_at_end"], 0)
        self.assertEqual(len(result["metadata"]["native_release_confirmations"]), 12)
        self.assertTrue(result["metadata"]["native_opportunity_cost"])
        for row in result["jobs"]:
            job = self.jobs[int(row["job_id"][1:])]
            rate = job.project("hera", "common").performance_evidence.value
            self.assertAlmostEqual(row["completion_s"] - row["start_s"], row["native_work"] / rate)
