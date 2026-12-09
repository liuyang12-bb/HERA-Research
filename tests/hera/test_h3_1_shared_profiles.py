"""Network regression, strict profile fences, and the common admission boundary."""
from dataclasses import replace
from itertools import count
import json
from unittest import TestCase
from unittest.mock import patch

from adapters.arena_admission import ARENA_SHA, ArenaAdmissionEpisode, ScopedArenaDatabase
from adapters.rubick_fallback import FallbackConfig
from benchmark.fixture import GIB, ROOT
from experiments.hera.h2_8.fixture import SOURCE, make_inventory, template, workload
from experiments.hera.h2_9_2.resource_replay import HeraEpisode, RubickEpisode, run_prepared
from experiments.hera.h3_1.profiles import MANIFEST, import_profiles, inventory_and_trace, step_time
from experiments.hera.h3_1.run import views
from hera.candidates import GeneratedCandidate
from hera.catalog import certified
from hera.ledger.indexed import ResourceStateSummary
from hera.models import Job, LinkKind, Unit
from hera.placement import JointPlacementOptimizer
from hera.resources import BandwidthDomain
from hera.resources.feasibility import resolve_candidate_constraints
from hera.scheduler.fragmentation import ForecastDemand
from hera.scheduler.incremental_fragmentation import DemandIndex
from hera.search.budget import SearchBudgetManager
from hera.search.placement import PlacementTemplate


class SharedProfileTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
        cls.provider, cls.workloads = import_profiles(cls.config)
        cls.views = views(cls.provider)

    def test_gang_network_unknown_matches_full_gate(self):
        base = make_inventory(4, 2, "roomy")
        left, right = base.nodes[0], base.nodes[3]
        work = workload(0)
        gang = template(work, "sim-A", 1, 1000, 8, .17, roles=2, pcie=False)
        rate = certified(100 * GIB, Unit.BYTES_PER_SECOND, SOURCE)
        job = Job("probe-islands", work, 1, SOURCE)
        for connected in (False, True):
            scope = (left.node_id, right.node_id) if connected else (left.node_id,)
            links = (BandwidthDomain("left", LinkKind.NETWORK, rate, scope),
                     BandwidthDomain("right", LinkKind.NETWORK, rate, (right.node_id,)))
            state = ResourceStateSummary(replace(base, nodes=(left, right), links=links))
            proposed = PlacementTemplate((("r0", left.node_id, left.gpus[:1]),
                                          ("r1", right.node_id, right.gpus[:1])), ("left", "right"))
            instance = gang.bind(job, proposed.bind(gang, state), state)
            allocation = instance.allocation
            self.assertEqual(resolve_candidate_constraints(allocation, state).result().status, "PASS")
            gate = JointPlacementOptimizer.evaluate(allocation, state)
            pool = (ForecastDemand("gang", (GeneratedCandidate(allocation, instance.prediction(), (SOURCE,)),)),)
            observed = DemandIndex(state, pool, 8).observe()
            if connected:
                self.assertEqual(gate.status, "PASS")
                self.assertEqual(observed.available, ("gang",))
            else:
                self.assertEqual(gate.status, "UNKNOWN")
                self.assertIn("GANG_NETWORK_UNVERIFIED", {check.code for check in gate.checks})
                self.assertEqual(observed.unknown, ("gang",))
                self.assertFalse(observed.available)

    def test_invalid_conflicted_and_out_of_view_profiles(self):
        for bad, raw in ((None, 1), (float("inf"), 1), (-1, 1), (1, 2)):
            with self.assertRaises(ValueError):
                step_time(bad, raw, "bad")
        common, full = (self.views[key] for key in ("common", "full"))
        self.assertNotEqual(common.profile_view_hash, full.profile_view_hash)
        self.assertEqual(common.allowed_execution_plan_ids, common.allowed_prediction_plan_ids)
        lean = next(key for key, row in self.provider.records.items() if row.arena_key is None)
        with self.assertRaises(KeyError):
            common.prediction(lean)
        with self.assertRaises(KeyError):
            common.execution(lean)
        with self.assertRaises(KeyError):
            common.arena_lookup(("bert", "760M", 256, "v100", 1, 1))
        self.assertIsNone(full.execution(lean).template.plan.parallelism)
        self.assertIsNone(full.execution(lean).template.plan.batch.microbatch_samples)

    def test_rubick_arena_and_hera_use_exact_same_profile_values(self):
        view = self.views["common"]
        inventory, trace = inventory_and_trace(self.config, self.workloads, "roomy")
        rubick = RubickEpisode(inventory, {key: view.execution(key).template for key in view.allowed_execution_plan_ids},
                              self.config, fallback_config=FallbackConfig(**self.config["fallback"]), profile_view=view)
        arena = ScopedArenaDatabase(view, -1e9)
        from types import SimpleNamespace

        for kind, (batch, offers) in view.rubick_offers().items():
            for count_gpu, row in offers.items():
                profile = view.execution(row["id"])
                model, version, global_batch, sku, nodes, cards = profile.arena_key
                query = SimpleNamespace(model_name=model, param_num=version, batch_size=global_batch, gpu_type=sku,
                                        num_hosts=nodes, num_devices_per_host=cards,
                                        only_opt=True, only_dp=False, search_max=False)
                passed, rate, _ = arena.query_db(query)
                self.assertTrue(passed)
                self.assertEqual(rate, rubick.matrices[kind][count_gpu][1][0][0])
                candidate, = view.catalog().profiles.lookup(profile.template.plan)
                self.assertEqual(rate, batch / candidate.seconds)
        self.assertEqual(trace[0].job.remaining_optimizer_steps, self.config["trace"][0][2])

    def test_actual_arena_core_and_rejected_offers_do_not_progress(self):
        view = self.views["common"]
        initial, trace = inventory_and_trace(self.config, self.workloads, "cpu-tight")
        entry = trace[0]
        job_id = entry.job.job_id
        engine = ArenaAdmissionEpisode(initial, view)
        with patch.object(engine.scheduler, "_fit_one_job", wraps=engine.scheduler._fit_one_job) as native:
            starts, audit = engine.admit(0, (entry,), {job_id: entry}, {})
        self.assertEqual(native.call_count, 2)
        self.assertEqual(len(starts), 1)
        self.assertTrue(engine.ledger.snapshot().usage())
        for proposal in audit["decisions"][0]["native_proposals"]:
            self.assertEqual(proposal["upstream_sha"], ARENA_SHA)
            self.assertEqual(proposal["function"], "Scheduler._fit_one_job")
            self.assertTrue(any(row["status"] == "HIT" for row in proposal["profile_queries"]))
        engine.release(job_id)
        self.assertFalse(engine.ledger.snapshot().usage())

        blocked = replace(initial, nodes=tuple(replace(n, cpu_capacity=certified(500, Unit.MILLICORES, SOURCE))
                                               for n in initial.nodes))
        refused = ArenaAdmissionEpisode(blocked, view)
        result = run_prepared({"horizon_s": 90}, "blocked", "arena",
                              lambda: (blocked, view.catalog(), (entry,), refused))
        self.assertEqual(result["termination"], "INCOMPLETE")
        self.assertEqual(result["incomplete_waiting_reasons"][job_id]["reason"], "NO_PLAN_FITS_EMPTY_INVENTORY")
        self.assertIsNone(result["jobs"][0]["start_s"])
        self.assertIsNone(result["jobs"][0]["completion_s"])
        self.assertFalse(refused.ledger.snapshot().allocations)

    def test_bounded_retries_release_or_retain_waiting_at_retry_limit(self):
        view = self.views["common"]
        inventory, trace = inventory_and_trace(self.config, self.workloads, "roomy")
        entry = trace[0]
        spec = {"budget_mode": "bounded", "horizon_s": 500, "max_idle_retries": 2, "retry_delay_s": 1}
        for recover in (True, False):
            catalog = view.catalog()
            episode = HeraEpisode(inventory, catalog, self.workloads, spec)
            calls = count()

            def fake_manager(config):
                ticks = count(step=6_000_000)
                def frozen():
                    return 0
                return SearchBudgetManager(config, clock=frozen if next(calls) and recover else lambda: next(ticks))

            with patch("hera.scheduler.scalable.SearchBudgetManager", side_effect=fake_manager):
                result = run_prepared(spec, "roomy", "hera", lambda: (inventory, catalog, (entry,), episode))
            self.assertEqual(result["rounds"][0]["decisions"][0]["status"], "SEARCH_INCOMPLETE")
            self.assertEqual(result["retry_events_s"], [1] if recover else [1, 2])
            self.assertFalse(result["claims_at_end"])
            if recover:
                self.assertEqual(result["jobs"][0]["start_s"], 1)
                self.assertEqual(result["termination"], "COMPLETE")
            else:
                self.assertEqual(result["stop_reason"], "RETRY_LIMIT")
                self.assertEqual(result["waiting_at_end"], [entry.job.job_id])
                self.assertIsNone(result["metrics"]["mean_jct"]["value"])
