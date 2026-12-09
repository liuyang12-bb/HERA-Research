"""Focused checks for event ordering, budget safety, and common accounting."""
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from adapters.budget import search_settings
from adapters.rubick import POLICY_FILE, RUBICK_SHA, native_smoke
from adapters.timing import SchedulerTiming
from benchmark.fixture import ROOT
from benchmark.metrics import summarize
from experiments.hera.h2_9_2.resource_fixture import build, SOURCE
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run
from experiments.hera.h2_9_2.run import DESIGN
from hera.catalog import certified
from hera.models import Unit
from hera.search.budget import SearchBudgetManager


def design():
    return json.loads(DESIGN.read_text(encoding="utf-8"))


class H292Tests(unittest.TestCase):
    def test_nested_policy_time_is_not_added_twice(self):
        timing = SchedulerTiming()

        def timed(callback, *args, **kwargs):
            result = callback(*args, **kwargs)
            return result, {"scheduler_wall_ns": 30 if callback is policy else 50,
                            "scheduler_cpu_ns": 20 if callback is policy else 40}

        def policy():
            return {}

        def outer():
            return timing.observe(policy)

        with patch("adapters.timing.measured", side_effect=timed):
            (_, nested), root = timing.observe(outer)
            _, independent = timing.observe(policy)
        self.assertEqual([nested["timing_role"], root["timing_role"], independent["timing_role"]],
                         ["subphase", "total", "total"])
        rows = [{"job_id": "a", "arrival_s": 0, "start_s": 0, "completion_s": 1}]
        reservation = {r: (None, "not available") for r in ("gpu", "cpu", "ram")}
        totals = summarize("gavel", rows, [nested, root, independent], reservation, "outermost")
        self.assertEqual(totals["scheduler_wall_time"].value, 80)
        self.assertEqual(totals["scheduler_cpu_time"].value, 60)
        self.assertEqual(nested["scheduler_wall_ns"], 30)

    def test_bounded_expiry_keeps_owner_pending_and_only_commits_after_retry(self):
        spec = {**design()["common"], "budget_mode": "bounded"}
        inventory, catalog, _, works, trace = build(spec, "cpu-tight")
        engine = HeraEpisode(inventory, catalog, works, spec)
        bounded = engine.scheduler.config
        self.assertEqual((bounded.per_job_search_budget_ms, bounded.scheduling_round_budget_ms), (5, 100))
        self.assertEqual(search_settings("deterministic_replay"),
                         replace(bounded, per_job_search_budget_ms=None, scheduling_round_budget_ms=None))
        first = trace[0]
        key = first.job.job_id
        ticks = iter(range(0, 100_000_000, 6_000_000))
        with patch("hera.scheduler.scalable.SearchBudgetManager",
                   side_effect=lambda config: SearchBudgetManager(config, clock=lambda: next(ticks))):
            starts, round_ = engine.admit(0, [first], {key: first}, {})
        self.assertEqual(starts, [])
        decision, = round_["decisions"]
        self.assertEqual(decision["status"], "SEARCH_INCOMPLETE")
        self.assertEqual(decision["limits"], ["JOB_TIME"])
        self.assertEqual(decision["candidate_outcomes"], ())
        self.assertEqual(engine.scheduler.queue.pending_ids, (key,))
        self.assertFalse(engine.ledger.snapshot().usage())
        with patch("hera.scheduler.scalable.SearchBudgetManager",
                   side_effect=lambda config: SearchBudgetManager(config, clock=lambda: 0)):
            starts, round_ = engine.admit(1, [], {key: first}, {})
        self.assertEqual(len(starts), 1)
        self.assertIn("PASS", [row[2] for row in round_["decisions"][0]["candidate_outcomes"]])
        self.assertFalse(engine.scheduler.queue.pending_ids)
        self.assertTrue(engine.ledger.snapshot().usage())
        engine.release(key)
        engine.ledger.validate()
        self.assertFalse(engine.ledger.snapshot().usage())

    @unittest.skipUnless((ROOT / POLICY_FILE).exists() and find_spec("autograd"), "Rubick submodule/profile dependencies")
    def test_actual_rubick_native_admission_scale_and_removal(self):
        result = native_smoke(design()["rubick_smoke"])
        self.assertEqual(result["observed_gpu_counts"], [1, 2, 0])
        self.assertEqual(result["source"], RUBICK_SHA)
        self.assertTrue(all(row["official_function"] == "MorphlingPolicy.optimize" for row in result["rounds"]))
        self.assertEqual(result["rounds"][1]["input_previous"]["gpu"], {"native-vit": [0]})

    @unittest.skipUnless((ROOT / POLICY_FILE).exists(), "Rubick submodule")
    def test_rejected_native_proposal_does_not_feed_back_as_running(self):
        spec = design()["common"]
        inventory, _, templates, _, trace = build(spec, "cpu-tight")
        first_node = replace(inventory.nodes[0], cpu_capacity=certified(3000, Unit.MILLICORES, SOURCE))
        inventory = replace(inventory, nodes=(first_node, *inventory.nodes[1:]))
        engine = RubickEpisode(inventory, templates, spec)
        first = trace[0]
        key = first.job.job_id
        for tick, arrivals in ((0, [first]), (1, [])):
            starts, row = engine.admit(tick, arrivals, {key: first}, {})
            self.assertEqual(starts, [])
            decision, = row["decisions"]
            self.assertEqual(decision["status"], "REJECTED_HARD_GATE")
            self.assertTrue(any(check["subject"] == "CPU/n0" for check in decision["checks"]))
            self.assertEqual(row["status_after_admission"], {key: "PENDING"})
            self.assertFalse(row["official_call"]["input_previous"]["gpu"])
            self.assertEqual(row["official_call"]["input_jobs"][key]["remaining_optimizer_steps"], 20)
        self.assertFalse(engine.ledger.snapshot().usage())

    def test_common_integrals_conserve_all_resources_and_release(self):
        spec = design()["common"]
        result = run(spec, "ram-tight", "hera")
        self.assertEqual(result["termination"], "COMPLETE")
        self.assertEqual(result["metrics"]["completed_jobs"]["value"], 12)
        self.assertEqual(result["claims_at_end"], {})
        raw = Counter()
        jobs = result["jobs"]
        for row in jobs:
            allocation = row["allocation"]
            duration = row["completion_s"] - row["start_s"]
            self.assertEqual(duration, row["optimizer_steps"] * allocation["step_s"])
            for kind, field in {"GPU_SLOT": "gpu_count", "HOST_RAM": "host_ram_bytes", "CPU": "cpu_m"}.items():
                raw[kind] += duration * allocation[field]
        self.assertEqual(raw, result["raw_reservation_integrals"])

    @unittest.skipUnless(find_spec("grpc_tools") and (ROOT / "upstream/gavel/scheduler/scheduler.py").exists(),
                         "Gavel submodule and grpc_tools")
    def test_gavel_idle_clock_can_drain_at_the_same_timestamp(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "tiny.json"
            subprocess.run([sys.executable, "-B", "-m", "experiments.hera.h2_9_2.run",
                            "--case", "gavel-waiting_no_future_arrival", "--out", str(path)],
                           cwd=ROOT, check=True, capture_output=True, timeout=45)
            result = json.loads(path.read_text(encoding="utf-8"))
        job = result["jobs"][2]
        self.assertEqual((job["arrival_s"], job["start_s"], job["completion_s"]), (100, 148.0, 172.0))
        at_boundary = [r for r in result["rounds"] if r["at_s"] == 148 and "allocations" in r]
        self.assertEqual(len(at_boundary), 2)
        self.assertEqual(list(at_boundary[0]["allocations"]), [])
        self.assertEqual(list(at_boundary[1]["allocations"]), ["j02"])
        self.assertEqual(at_boundary[1]["before"]["last_reset_s"], 0)
        arrivals = result["metadata"]["arrival_events"]
        self.assertEqual(arrivals[2]["entered_scheduler_s"], 108.0)
