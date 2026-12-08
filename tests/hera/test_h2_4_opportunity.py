"""H2.4 policy counterfactuals and measurement binding checks without a GPU."""

from dataclasses import replace
import copy
import json
from pathlib import Path
import unittest

from experiments.hera.h2_3.fixtures import demonstrations, grouped_inputs, policies
from experiments.hera.h2_4.calibration.collect import summarize
from experiments.hera.h2_4.calibration.profiles import hardware_key, identified, metric, stats, validate_profile
from experiments.hera.h2_4.run_replay import make_policy, run_policy
from hera.models import EvidenceStatus, ResourceEvidence, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import ResourceKey, ResourceKind
from hera.scheduler.opportunity import envelope_prices
from hera.scheduler.policies import CandidateEvaluation


class OpportunityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = {demo.scenario: demo for demo in demonstrations()}
        cls.config = policies()["HeraJoint"]

    def plan_options(self, trace):
        job = trace.jobs["focus"]
        options = trace.provider(job).options
        assessments = tuple(CandidateEvaluation(option, JointPlacementOptimizer.evaluate(option.allocation, trace.snapshot), True)
                            for option in options)
        return job, assessments

    def test_cpu_envelope_charges_positive_price_only_under_pressure(self):
        key = ResourceKey(ResourceKind.CPU, "b-compact")
        for scenario, expected in (("loose", 0), ("cpu_tight", 1)):
            traces = [trace for trace in grouped_inputs() if trace.scenario == scenario]
            trace, owner = next((trace, req.owner) for trace in traces for req in trace.requests if req.kind == "cpu")
            reports = [JointPlacementOptimizer.evaluate(option.allocation, trace.snapshot)
                       for option in trace.provider(trace.jobs[owner]).options]
            prices = envelope_prices(trace.snapshot, reports, min_free_gpus=2)
            self.assertEqual(prices[key]["price_multiplier"], expected)

    def test_pressure_prices_missing_evidence_as_unresolved(self):
        example = self.examples["cpu_demo"]
        job, assessments = self.plan_options(example)
        option = assessments[0].option
        req = option.allocation.requirements
        missing = ResourceEvidence.unknown(Unit.MILLICORES, req.binding.source, "Unmeasured CPU requirement")
        cpu = tuple(replace(row, reserved=missing) for row in req.cpu)
        changed = replace(option.allocation, requirements=replace(req, cpu=cpu))
        report = JointPlacementOptimizer.evaluate(changed, example.snapshot)
        self.assertEqual(report.status, "UNKNOWN")
        self.assertEqual(envelope_prices(example.snapshot, (report,), min_free_gpus=2), {})
        for name in ("PressureGated", "OpportunityAware"):
            policy = make_policy(name, self.config, example.forecast)
            self.assertFalse(policy.rank(example.snapshot, job, (CandidateEvaluation(option, report, True),)))

    def test_opportunity_charges_fast_plan_only_for_cpu_in_cpu_example(self):
        trace = self.examples["cpu_demo"]
        job, assessments = self.plan_options(trace)
        policy = make_policy("OpportunityAware", self.config, trace.forecast)
        pools = {owner: trace.provider(item).options for owner, item in trace.jobs.items() if owner != "background"}
        policy.set_round(tuple(trace.jobs[x] for x in pools), pools)
        chosen = policy.rank(trace.snapshot, job, assessments)
        self.assertEqual(chosen[0].evaluation.option.allocation.plan.strategy, "cpu-light")
        self.assertEqual(chosen[0].score.cpu_shadow_cost, 0)
        fast = next(row for row in chosen if row.evaluation.option.allocation.plan.strategy == "cpu-fast")
        self.assertGreater(fast.score.cpu_shadow_cost, 0)
        self.assertEqual(fast.score.ram_shadow_cost, 0)
        evidence = policy.last_explanations[fast.evaluation.option.candidate_id]
        self.assertEqual(evidence["visible_queue_demands"], ["peer"])
        self.assertIn({"demand": "peer", "family": "queue", "state": "BLOCKED", "host_domains": ["CPU/b-compact"]},
                      evidence["demand_changes"])

    def test_only_gpu_slot_loss_does_not_count_as_host_opportunity(self):
        trace = self.examples["cpu_demo"]
        job, assessments = self.plan_options(trace)
        entry = next(row for row in assessments if row.option.allocation.plan.strategy == "cpu-fast")
        peer = trace.jobs["peer"]
        selected_gpu = entry.option.placement_key
        peer_options = tuple(option for option in trace.provider(peer).options if option.placement_key == selected_gpu)
        policy = make_policy("OpportunityAware", self.config, type(trace.forecast)())
        policy.set_round((job, peer), {"peer": peer_options})
        choice, = policy.rank(trace.snapshot, job, (entry,))
        self.assertEqual(choice.score.cpu_shadow_cost, 0)
        detail = policy.last_explanations[entry.option.candidate_id]
        self.assertEqual(detail["demand_changes"][0]["host_domains"], [])

    def test_slow_plan_remains_outside_service_regret_budget(self):
        trace = self.examples["ram_demo"]
        job, assessments = self.plan_options(trace)
        output = []
        for entry in assessments:
            option = entry.option
            if option.allocation.plan.strategy == "ram-light":
                time = replace(option.prediction.iteration_time, value=10.0, status=EvidenceStatus.EXACT)
                option = replace(option, prediction=replace(option.prediction, iteration_time=time))
            output.append(replace(entry, option=option))
        for name in ("PressureGated", "OpportunityAware"):
            policy = make_policy(name, self.config, trace.forecast)
            ranking = policy.rank(trace.snapshot, job, output)
            self.assertTrue(all(row.evaluation.option.iteration_seconds == 1.75 for row in ranking))
            self.assertEqual(sum("excluded" in explanation for explanation in policy.last_explanations.values()), 2)

    def test_explanation_matches_actual_selected_pass(self):
        trace = self.examples["ram_demo"]
        expected = {owner: tuple(c.candidate_id for c in trace.provider(job).options) for owner, job in trace.jobs.items()}
        run = run_policy(trace, "OpportunityAware", self.config, expected)
        decision = run["rounds"][0]["decisions"][0]
        self.assertEqual(decision["selected_plan"], "ram-light")
        self.assertIn(decision["selected"], decision["ranking_explanation"]["scores"])
        self.assertEqual(run["termination"], "COMPLETE")


def complete_identity():
    w = identified("workload", {"variant": "TEST_FIXTURE_ID_ONLY"})
    g = identified("gpu_configuration", {"sku": "TEST", "count": 1})
    e = identified("execution_plan", {"workload_id": w["id"], "gpu_configuration_id": g["id"],
                                      "global_batch": 8, "microbatch": 4, "accumulation_steps": 2})
    p = identified("placement", {"gpu_configuration_id": g["id"], "device_keys": [hardware_key("fixture")]})
    return {
        "schema_version": 1, "source_class": "MEASURED_TRAINING",
        "evidence_source": {"source_class": "MEASURED_TRAINING", "collector": "UNIT_TEST_ZERO_MEASUREMENT"},
        "workload": w, "gpu_configuration": g, "execution_plan": e, "placement": p,
        "binding": {"workload_id": w["id"], "plan_id": e["id"], "placement_id": p["id"]},
        "cpu_requirement": {"quota": metric(None, "millicores", "JOB", "fixture")},
        "host_memory_requirement": {}, "gpu_observation": {}, "performance_prediction": {},
    }


class ProfileTests(unittest.TestCase):
    def test_identity_tampering_fails_even_if_name_is_unchanged(self):
        original = complete_identity()
        validate_profile(original)
        tampered = copy.deepcopy(original)
        tampered["gpu_configuration"]["sku"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "gpu_configuration identity"):
            validate_profile(tampered)

    def test_measured_identity_cannot_omit_placement(self):
        record = complete_identity()
        record["placement"] = None
        with self.assertRaisesRegex(ValueError, "complete identity"):
            validate_profile(record)

    def test_pressure_measurement_missing_is_not_a_valid_zero(self):
        record = complete_identity()
        record["cpu_requirement"]["quota"]["value"] = 0
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            validate_profile(record)

    def test_public_profile_can_preserve_unknown_identity(self):
        row = complete_identity()
        row["source_class"] = row["evidence_source"]["source_class"] = "PUBLIC_PROFILE"
        row["workload"] = row["execution_plan"] = row["gpu_configuration"] = row["placement"] = None
        row["binding"] = dict.fromkeys(row["binding"])
        self.assertIs(validate_profile(row), row)

    def test_aggregation_cannot_mix_placements_with_matching_workload_label(self):
        first = complete_identity()
        second = copy.deepcopy(first)
        second["placement"] = identified("placement", {"gpu_configuration_id": first["gpu_configuration"]["id"],
                                                         "device_keys": [hardware_key("distinct-fixture")]})
        second["binding"]["placement_id"] = second["placement"]["id"]
        for profile in (first, second):
            profile.update({"configuration": "same", "phase": "SOLO"})
        with self.assertRaisesRegex(ValueError, "different workload/plan/placement"):
            summarize("same", [first, second])

    def test_repeat_summary_exposes_p95_and_range(self):
        self.assertEqual(stats([2.0, 4.0, 3.0]),
                         {"n": 3, "mean": 3, "p50": 3, "p95": 4, "min": 2, "max": 4})

    def test_profile_schema_has_three_source_labels(self):
        checkout = Path(__file__).resolve().parents[2]
        schema = json.loads((checkout / "experiments/hera/h2_4/calibration/profile.schema.json").read_text())
        self.assertEqual(set(schema["properties"]["source_class"]["enum"]),
                         {"MEASURED_TRAINING", "PUBLIC_PROFILE", "SYNTHETIC_FIXTURE"})
