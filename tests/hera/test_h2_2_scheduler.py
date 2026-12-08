"""Atomic policy admission, event lifetime and reproducible experiment checks."""

from dataclasses import replace
from pathlib import Path
import unittest

from experiments.hera.h2_2.fixtures import FALLBACK, FAST, FLEX, GENERATOR, GANG, build_job, inventory, scenario
from experiments.hera.h2_2.public_replay import MODES, cpu_preference, observed_cpu_pool
from experiments.hera.h2_2.run_replay import CONFIG, ORDER_SEEDS, arrival_orders
from hera.candidates import EvidenceCatalog
from hera.ledger import GenerationConflict, NodeResourceLedger
from hera.models import EvidenceStatus
from hera.profiles import RubickProfileAdapter
from hera.scheduler import GPUOnlyPolicy, HeraJointPolicy, JobSubmit, Scheduler, SchedulerConfig, SequentialPolicy, TraceReplay
from hera.scheduler.policies import RankedChoice


ROOT = Path(__file__).resolve().parents[2]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = inventory()
        self.config = SchedulerConfig.read(CONFIG)

    def pool(self, owner, recipes):
        job, catalog, evidence = build_job(owner, recipes, self.snapshot)
        return job, GENERATOR.generate(job, catalog, self.snapshot, evidence)

    def test_gpu_only_diagnostic_cannot_commit_infeasible_preference(self):
        job, pool = self.pool("cpu-choice", (FAST, FALLBACK))
        ledger = NodeResourceLedger(self.snapshot)
        decision, = Scheduler(ledger, GPUOnlyPolicy()).schedule(self.snapshot, (job,), {job.job_id: pool.options})
        self.assertEqual(decision.outcome, "DEFERRED")
        self.assertEqual(len(decision.attempted), 1)
        preferred = next(row for row in decision.evaluations if row.option.candidate_id == decision.attempted[0])
        self.assertEqual(preferred.option.allocation.plan.strategy, FAST.name)
        self.assertEqual(preferred.feasibility.status, "FAIL")
        self.assertEqual(ledger.snapshot(), self.snapshot)

    def test_sequential_falls_back_to_other_sku(self):
        job, pool = self.pool("cpu-choice", (FAST, FALLBACK))
        ledger = NodeResourceLedger(self.snapshot)
        (decision,) = Scheduler(ledger, SequentialPolicy()).schedule(self.snapshot, (job,), {job.job_id: pool.options})
        self.assertEqual(decision.outcome, "STARTED")
        self.assertGreater(len(decision.attempted), 1)
        self.assertEqual(decision.selected.allocation.plan.gpu.skus, {"A40"})
        self.assertEqual(decision.selected.allocation.plan.strategy, FALLBACK.name)
        self.assertEqual(decision.lease.state, "COMMITTED")

    def test_cpu_alone_can_change_gpu_sku_and_plan(self):
        cpu_heavy = replace(FAST, name="fast-cpu-heavy", cpu_per_rank=3200, ram_gib_per_rank=7)
        job, pool = self.pool("cpu-only-binding", (cpu_heavy, FALLBACK))
        options = {job.job_id: pool.options}
        (gpu_only,) = Scheduler(NodeResourceLedger(self.snapshot), GPUOnlyPolicy()).schedule(
            self.snapshot, (job,), options)
        (joint,) = Scheduler(NodeResourceLedger(self.snapshot), HeraJointPolicy(self.config)).schedule(
            self.snapshot, (job,), options)
        self.assertEqual(gpu_only.outcome, "DEFERRED")
        self.assertEqual(joint.selected.allocation.plan.strategy, FALLBACK.name)
        self.assertEqual(joint.selected.allocation.plan.gpu.skus, {"A40"})
        failed = [check.subject for option in joint.evaluations if option.option.allocation.plan.strategy == cpu_heavy.name
                  for check in option.feasibility.checks if check.status == "FAIL"]
        self.assertTrue(failed)
        self.assertTrue(all(subject.startswith("CPU/c-accelerated/") for subject in failed))

    def test_joint_scores_only_known_feasible_options(self):
        job, pool = self.pool("cpu-choice", (FAST, FALLBACK))
        (decision,) = Scheduler(NodeResourceLedger(self.snapshot), HeraJointPolicy(self.config)).schedule(
            self.snapshot, (job,), {job.job_id: pool.options})
        eligible = {row.option.candidate_id for row in decision.evaluations if row.eligible}
        self.assertEqual(set(decision.ranking), eligible)
        self.assertEqual(decision.score.reconfiguration_cost, 0)
        self.assertGreater(decision.score.cpu_shadow_cost, 0)
        self.assertGreater(decision.score.ram_shadow_cost, 0)

    def test_all_policies_see_same_pool(self):
        job, pool = self.pool("cpu-choice", (FAST, FALLBACK))
        ids = tuple(option.candidate_id for option in pool.options)
        for policy in (GPUOnlyPolicy(), SequentialPolicy(), HeraJointPolicy(self.config)):
            (decision,) = Scheduler(NodeResourceLedger(self.snapshot), policy).schedule(
                self.snapshot, (job,), {job.job_id: pool.options})
            self.assertEqual(tuple(row.option.candidate_id for row in decision.evaluations), ids)

    def test_unknown_demand_is_not_admitted_by_any_policy(self):
        job, catalog, _ = build_job("unknown", (FLEX,), self.snapshot)
        pool = GENERATOR.generate(job, catalog, self.snapshot, EvidenceCatalog())
        for policy in (GPUOnlyPolicy(), SequentialPolicy(), HeraJointPolicy(self.config)):
            ledger = NodeResourceLedger(self.snapshot)
            (decision,) = Scheduler(ledger, policy).schedule(self.snapshot, (job,), {job.job_id: pool.options})
            self.assertEqual(decision.outcome, "DEFERRED")
            self.assertEqual({row.feasibility.status for row in decision.evaluations}, {"UNKNOWN"})
            self.assertEqual(ledger.snapshot(), self.snapshot)

    def test_pending_jobs_see_earlier_lease_same_round(self):
        a, first = self.pool("a", (FLEX,))
        b, second = self.pool("b", (FLEX,))
        ledger = NodeResourceLedger(self.snapshot)
        ordered = {a.job_id: first.options[:1], b.job_id: second.options[:1]}
        x, y = Scheduler(ledger, SequentialPolicy()).schedule(self.snapshot, (a, b), ordered)
        self.assertEqual((x.outcome, y.outcome), ("STARTED", "DEFERRED"))
        self.assertGreater(y.generation, x.generation)
        self.assertEqual(y.evaluations[0].feasibility.status, "FAIL")
        ledger.validate()

    def test_stale_round_rejected_before_policy_runs(self):
        job, pool = self.pool("owner", (FLEX,))
        ledger = NodeResourceLedger(self.snapshot)
        ledger.reserve(pool.options[0].allocation, self.snapshot.generation)
        with self.assertRaises(GenerationConflict):
            Scheduler(ledger, SequentialPolicy()).schedule(self.snapshot, (job,), {job.job_id: pool.options})

    def test_reservation_generation_conflict_is_reported_for_retry(self):
        class ConflictingLedger(NodeResourceLedger):
            def reserve(self, candidate, expected_generation):
                raise GenerationConflict("fixture conflict")

        job, pool = self.pool("owner", (FLEX,))
        ledger = ConflictingLedger(self.snapshot)
        (decision,) = Scheduler(ledger, SequentialPolicy()).schedule(
            self.snapshot, (job,), {job.job_id: pool.options})
        self.assertEqual(decision.outcome, "RETRY")
        self.assertIn("fixture conflict", decision.error)
        self.assertEqual(ledger.snapshot(), self.snapshot)

    def test_commit_exception_rolls_back_all_claims(self):
        class BrokenCommitLedger(NodeResourceLedger):
            def commit(self, lease_id):
                raise RuntimeError("fixture commit failure")

        job, pool = self.pool("owner", (FLEX,))
        ledger = BrokenCommitLedger(self.snapshot)
        with self.assertRaisesRegex(RuntimeError, "fixture commit failure"):
            Scheduler(ledger, SequentialPolicy()).schedule(self.snapshot, (job,), {job.job_id: pool.options})
        self.assertEqual(ledger.snapshot().usage(), {})
        self.assertEqual(ledger.snapshot().allocations[0].state, "ROLLED_BACK")
        ledger.validate()

    def test_policy_cannot_inject_evaluations(self):
        class InjectedPolicy:
            def rank(self, snapshot, job, evaluations):
                return (RankedChoice(replace(evaluations[0])),)

        job, pool = self.pool("owner", (FLEX,))
        ledger = NodeResourceLedger(self.snapshot)
        with self.assertRaisesRegex(ValueError, "shared checker"):
            Scheduler(ledger, InjectedPolicy()).schedule(self.snapshot, (job,), {job.job_id: pool.options})
        self.assertEqual(ledger.snapshot(), self.snapshot)

    def test_fragmentation_preference_preserves_rich_gang(self):
        snapshot, jobs, provider, forecast = scenario("fragmentation")
        flex = jobs["flex"]
        choices = {flex.job_id: provider(flex).options}
        placement = {}
        states = {}
        for policy in (SequentialPolicy(), HeraJointPolicy(self.config, forecast)):
            ledger = NodeResourceLedger(snapshot)
            (decision,) = Scheduler(ledger, policy).schedule(snapshot, (flex,), choices)
            placement[policy.name] = decision.selected.placement_key[0][0]
            states[policy.name] = forecast.observe(ledger.snapshot())
        self.assertEqual(placement, {"Sequential": "a-rich", "HeraJoint": "b-compact"})
        self.assertIn("reserve-rich-gang", states["Sequential"].blocked)
        self.assertIn("reserve-rich-gang", states["HeraJoint"].available)
        self.assertLess(states["HeraJoint"].score, states["Sequential"].score)

    def test_no_forecast_has_no_fragmentation_observation(self):
        job, pool = self.pool("owner", (FLEX,))
        joint = HeraJointPolicy(self.config)
        (decision,) = Scheduler(NodeResourceLedger(self.snapshot), joint).schedule(
            self.snapshot, (job,), {job.job_id: pool.options})
        self.assertIsNone(joint.fragmentation.observe(self.snapshot).score)
        self.assertEqual(decision.score.fragmentation_cost, 0)


class ReplayTests(unittest.TestCase):
    def setup_replay(self, count=2, steps=1, estimated=False):
        snapshot = inventory()
        jobs, pools = [], {}
        for i in range(count):
            job, catalog, evidence = build_job(f"task-{i}", (GANG,), snapshot, steps=steps)
            job_options = GENERATOR.generate(job, catalog, snapshot, evidence)
            # Both jobs need the same concrete gang in this fixture.
            option = next(option for option in job_options.options if option.placement_key[0][0] == "a-rich")
            if estimated:
                timing = replace(option.prediction.iteration_time, status=EvidenceStatus.ESTIMATED)
                option = replace(option, prediction=replace(option.prediction, iteration_time=timing))
            jobs.append(job)
            pools[job.job_id] = replace(job_options, options=(option,))
        ledger = NodeResourceLedger(snapshot)
        replay = TraceReplay(Scheduler(ledger, SequentialPolicy()), lambda job: pools[job.job_id])
        return ledger, jobs, replay

    def test_completion_releases_gpu_then_starts_pending_job(self):
        ledger, jobs, replay = self.setup_replay()
        result = replay.run((JobSubmit(0.0, jobs[0]), JobSubmit(1.0, jobs[1])),
                            horizon_seconds=8, simulate_execution=True)
        self.assertEqual(result.completions, {"task-0": 2.0, "task-1": 4.0})
        self.assertIn((2.0, "ResourceRelease", "task-0"), result.events)
        self.assertIn((2.0, "SchedulingRound", ""), result.events)
        self.assertEqual(ledger.snapshot().usage(), {})
        self.assertAlmostEqual(result.mean_jct_seconds, 2.5)

    def test_same_timestamp_release_precedes_submission_and_round(self):
        _, jobs, replay = self.setup_replay()
        result = replay.run((JobSubmit(0.0, jobs[0]), JobSubmit(2.0, jobs[1])),
                            horizon_seconds=8, simulate_execution=True)
        self.assertEqual([name for at, name, owner in result.events if at == 2.0],
                         ["JobComplete", "ResourceRelease", "JobSubmit", "SchedulingRound"])

    def test_same_timestamp_submissions_coalesce_and_keep_fifo(self):
        _, jobs, replay = self.setup_replay()
        result = replay.run(tuple(JobSubmit(0.0, job) for job in reversed(jobs)),
                            horizon_seconds=8, simulate_execution=True)
        self.assertEqual(list(result.completions.items()), [("task-1", 2.0), ("task-0", 4.0)])
        self.assertEqual(len([record for record in result.rounds if record.at == 0.0]), 1)

    def test_estimated_timing_has_no_simulated_completion(self):
        _, jobs, replay = self.setup_replay(count=1, estimated=True)
        result = replay.run((JobSubmit(0.0, jobs[0]),), horizon_seconds=8, simulate_execution=True)
        self.assertEqual(result.running, ("task-0",))
        self.assertEqual(result.completions, {})
        self.assertIsNone(result.mean_jct_seconds)
        self.assertIsNone(result.completed_samples)

    def test_horizon_tracks_both_running_and_pending_jobs(self):
        _, jobs, replay = self.setup_replay(steps=8)
        result = replay.run((JobSubmit(0.0, jobs[0]), JobSubmit(1.0, jobs[1])),
                            horizon_seconds=8, simulate_execution=True)
        self.assertEqual(result.running, ("task-0",))
        self.assertEqual(result.pending, ("task-1",))
        self.assertAlmostEqual(result.utilization["GPU_SLOT"], 2 / 6)

    def test_different_workloads_do_not_aggregate_goodput(self):
        _, jobs, replay = self.setup_replay()
        result = replay.run(tuple(JobSubmit(0.0, job) for job in jobs), horizon_seconds=8, simulate_execution=True)
        self.assertEqual(len(result.completions), 2)
        self.assertIsNone(result.completed_samples)

    def test_sample_total_is_available_for_homogeneous_exact_replay(self):
        _, jobs, replay = self.setup_replay(count=1, steps=2)
        result = replay.run((JobSubmit(0.0, jobs[0]),), horizon_seconds=8, simulate_execution=True)
        self.assertEqual(result.completed_samples, 16)

    def test_duplicate_submission_is_rejected(self):
        _, jobs, replay = self.setup_replay(count=1)
        event = JobSubmit(0.0, jobs[0])
        with self.assertRaisesRegex(ValueError, "Duplicate submission"):
            replay.run((event, event), horizon_seconds=8)


class ExperimentInputTests(unittest.TestCase):
    def test_ten_reproducible_unique_orders_per_seed(self):
        labels = ("a", "b", "c", "d")
        for seed in ORDER_SEEDS.values():
            orders = arrival_orders(labels, seed)
            self.assertEqual(len(set(orders)), 10)
            self.assertEqual(orders, arrival_orders(reversed(labels), seed))

    def test_observed_rubick_cpu_envelope_changes_plan_without_ram_claim(self):
        pool = observed_cpu_pool(RubickProfileAdapter(ROOT))
        for mode in MODES:
            for budget, expected in ((2, 1 if mode == "GPUOnly" else 4), (4, 1)):
                preference, _ = cpu_preference(pool, mode, budget, 46)
                self.assertEqual(preference.profile.gpu_count, expected)
                self.assertEqual(preference.profile.raw_plan, "221" if expected == 4 else "zero-offload+gc")
                self.assertIsNone(preference.profile.gpu_sku)
                self.assertEqual(preference.profile.host_ram_requirement.status, EvidenceStatus.UNKNOWN)
