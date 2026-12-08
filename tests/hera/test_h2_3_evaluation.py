"""H2.3 regressions for paired inputs, archive boundaries and full-cohort accounting."""

from dataclasses import asdict
import unittest

from experiments.hera.h2_3.evaluation import cohort_metrics, comparison, execute, input_manifest, per_job_rows
from experiments.hera.h2_3.fixtures import ABLATIONS, DESIGN, Request, demonstrations, grouped_inputs, policies
from experiments.hera.h2_3.public_profiles import public_manifest
from experiments.hera.h2_3.run_evaluation import means_by_group
from hera.candidates import CandidateSet
from hera.ledger import NodeResourceLedger
from hera.scheduler import Scheduler, SequentialPolicy, TraceReplay


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demos = {trace.scenario: trace for trace in demonstrations()}
        cls.configs = policies()

    def test_focal_plans_both_pass_at_the_core_decision_and_trade_resources_for_time(self):
        for demo, scarce in (("cpu_demo", "cpu_millicores"), ("ram_demo", "host_ram_bytes")):
            with self.subTest(demo=demo):
                trace = self.demos[demo]
                expected, manifest = input_manifest(trace)
                rows = manifest["pools"]["focus"]
                self.assertTrue(all(row["alone"]["status"] == "PASS" for row in rows))
                self.assertEqual({(row["plan"]["workload"]["key"], row["plan"]["batch"]["global_samples"])
                                  for row in rows}, {(trace.jobs["focus"].workload.key, 8)})
                self.assertEqual({rel["relation"] for rel in manifest["dominance_at_equal_gpu_mapping"]["focus"]},
                                 {"TRADEOFF"})
                by_plan = {row["plan"]["strategy"]: row["objectives"] for row in rows}
                fast, light = sorted(by_plan.values(), key=lambda row: row["seconds_per_step"])
                self.assertGreater(fast[scarce], light[scarce])
                for policy, suffix in (("Sequential", "-fast"), ("HeraJoint", "-light")):
                    run = execute(trace, policy, self.configs[policy], expected, manifest, mode="drain")
                    before = run["rounds"][0]["decisions"][0]
                    self.assertEqual(before["waiting_at_decision"], ["focus", "peer"])
                    self.assertEqual({row["status"] for row in before["evaluations"]}, {"PASS"})
                    self.assertEqual(set(expected["focus"]), {row["candidate_id"] for row in before["evaluations"]})
                    self.assertTrue(before["selected_plan"].endswith(suffix))

    def test_pair_uses_same_hard_admission_with_only_ordering_and_cost_changes(self):
        trace = self.demos["cpu_demo"]
        expect, manifest = input_manifest(trace)
        runs = [execute(trace, policy, self.configs[policy], expect, manifest, mode="drain")
                for policy in ("Sequential", "HeraJoint", *ABLATIONS)]
        self.assertEqual({run["input_digest"] for run in runs}, {manifest["input_digest"]})
        first_decisions = [run["rounds"][0]["decisions"][0] for run in runs]
        self.assertTrue(all(row["evaluations"] == first_decisions[0]["evaluations"] for row in first_decisions))
        self.assertEqual(comparison(runs)["outcome_complete_mean_jct_seconds"], "improved")

    def test_ablation_changes_only_declared_weights(self):
        base = asdict(self.configs["HeraJoint"])
        for name, overrides in DESIGN["ablation_overrides"].items():
            variant = asdict(self.configs[name])
            self.assertEqual(base["horizon_seconds"], variant["horizon_seconds"])
            self.assertEqual({key: value for key, value in variant["weights"].items()
                              if value != base["weights"][key]}, overrides)

    def test_drain_finishes_at_actual_last_completion(self):
        trace = self.demos["cpu_demo"]
        runner = TraceReplay(Scheduler(NodeResourceLedger(trace.snapshot), SequentialPolicy()), trace.provider)
        result = runner.run(trace.submits(), horizon_seconds=100, simulate_execution=True, drain=True)
        self.assertEqual(result.termination, "COMPLETE")
        self.assertEqual(set(result.completions), set(trace.jobs))
        self.assertEqual(result.observation_end_seconds, max(result.completions.values()))

    def test_drain_keeps_blocked_pending_job(self):
        trace = self.demos["cpu_demo"]
        event = trace.submits()[:1]
        provider = lambda job: CandidateSet((), 0, False, 0)
        runner = TraceReplay(Scheduler(NodeResourceLedger(trace.snapshot), SequentialPolicy()), provider)
        result = runner.run(event, horizon_seconds=100, simulate_execution=True, drain=True)
        self.assertEqual(result.pending, ("focus",))
        self.assertEqual(result.termination, "BLOCKED")
        self.assertEqual(result.observation_end_seconds, event[0].at)

    def test_drain_keeps_running_and_unsent_jobs_at_safety_limit(self):
        trace = self.demos["cpu_demo"]
        runner = TraceReplay(Scheduler(NodeResourceLedger(trace.snapshot), SequentialPolicy()), trace.provider)
        tiny_cap = 0.25
        result = runner.run(trace.submits(), horizon_seconds=tiny_cap, simulate_execution=True, drain=True)
        self.assertEqual(result.termination, "SAFETY_LIMIT")
        self.assertEqual(result.running, ("focus",))
        self.assertEqual(result.pending, ("peer",))
        self.assertNotIn("background", result.submissions)
        starts = {"focus": {"at_seconds": 0, "candidate_id": result.starts["focus"].selected.candidate_id}}
        rows = per_job_rows(trace.requests, result.submissions, starts, result.completions, result.observation_end_seconds)
        self.assertEqual([row["status"] for row in rows], ["RUNNING", "PENDING", "NOT_SUBMITTED"])
        self.assertEqual(cohort_metrics(rows)["unfinished_jobs"], 3)
        self.assertIsNone(cohort_metrics(rows)["complete_mean_jct_seconds"])

    def test_per_job_metrics_reconstruct_makespan_and_do_not_coerce_partial_jct(self):
        requests = (Request("a", "cpu", 2, 1), Request("b", "peer-cpu", 2, 2))
        submitted = {"a": 1, "b": 2}
        starts = {"a": {"at_seconds": 3, "candidate_id": "x"}, "b": {"at_seconds": 6, "candidate_id": "y"}}
        rows = per_job_rows(requests, submitted, starts, {"a": 6, "b": 8}, 8)
        expected = {"complete_mean_jct_seconds": 5.5, "complete_mean_wait_seconds": 3,
                    "complete_makespan_seconds": 7}
        for key, value in expected.items():
            self.assertEqual(cohort_metrics(rows)[key], value)
        partial = cohort_metrics((rows[0], {**rows[1], "status": "RUNNING",
                                           "completion_seconds": None, "jct_seconds": None}))
        self.assertEqual(partial["completed_subset_mean_jct_seconds"], 5)
        self.assertTrue(all(partial[key] is None for key in expected))

    def test_incomplete_trace_cannot_be_omitted_from_group_cohort_metric(self):
        partial = {"scenario": "fixture", "mode": "drain", "policy": "Sequential", "termination": "BLOCKED",
                   "unfinished_jobs": 1, "complete_mean_jct_seconds": None, "complete_mean_wait_seconds": None,
                   "complete_makespan_seconds": None}
        complete = {**partial, "termination": "COMPLETE", "unfinished_jobs": 0,
                    "complete_mean_jct_seconds": 4, "complete_mean_wait_seconds": 1, "complete_makespan_seconds": 8}
        means, _ = means_by_group((partial, complete), ())
        result = means["fixture"]["drain"]["Sequential"]
        self.assertEqual(result["traces"], 2)
        self.assertEqual(result["complete_cohort_traces"], 1)
        self.assertIsNone(result["complete_mean_jct_seconds"])

    def test_grouped_draws_have_real_variation_and_all_options_can_run_alone(self):
        counts = {name: set() for name in DESIGN["conditions"]}
        for trace in grouped_inputs():
            expected, manifest = input_manifest(trace)
            signature = tuple((req.kind, req.steps, req.arrival_seconds) for req in trace.requests)
            self.assertNotIn(signature, counts[trace.scenario])
            counts[trace.scenario].add(signature)
            self.assertEqual(set(expected), {req.owner for req in trace.requests})
            self.assertTrue(all(row["alone"]["status"] == "PASS"
                                for rows in manifest["pools"].values() for row in rows))
        self.assertEqual({len(values) for values in counts.values()}, {10})

    def test_pair_rejects_different_inputs(self):
        trace = self.demos["cpu_demo"]
        expected, manifest = input_manifest(trace)
        runs = [execute(trace, name, self.configs[name], expected, manifest, mode="drain")
                for name in ("Sequential", "HeraJoint")]
        runs[-1]["input_digest"] = "another trace"
        with self.assertRaisesRegex(ValueError, "share a trace"):
            comparison(runs)



class ArchiveTests(unittest.TestCase):
    def test_all_effective_rubick_rows_and_actual_breakpoints(self):
        archive = public_manifest()
        rubick = archive["rubick_adapter"]
        self.assertEqual(rubick["published_rows_for_model"], 21)
        self.assertEqual(rubick["eligible_source_rows"], 17)
        self.assertEqual({row["source_line"] for row in rubick["excluded_rows"]}, {3, 16, 17, 18})
        self.assertTrue(all("ZERO_REPORTED_TIME" in row["reasons"] for row in rubick["excluded_rows"]))
        lookup = {(row["thread_cap_per_gpu"], row["lower_threshold_seconds_inclusive"]): row
                  for row in archive["breakpoints"]}
        for cap, cutoff, gpu, line in ((2, 46, 4, 10), (4, 46, 1, 22), (2, 66, 1, 21), (2, 1.165, 32, 7)):
            row = lookup[cap, cutoff]
            self.assertEqual(row["gpu_count"], gpu)
            self.assertEqual(row["source_line"], line)
            self.assertEqual(row["deployment"], "UNKNOWN")
