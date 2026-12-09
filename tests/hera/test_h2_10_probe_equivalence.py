"""Bounded targeted checks for probe equivalence, external fallback, and diagnostics."""
from collections import Counter
from dataclasses import replace
from json import loads
from unittest import TestCase
from unittest.mock import patch

from adapters.budget import search_settings
from adapters.rubick_fallback import FallbackConfig, feasible_fallback
from benchmark.replay_diagnostics import SampleLimits
from experiments.hera.h2_8.fixture import probes
from experiments.hera.h2_9_2 import resource_replay
from experiments.hera.h2_9_2.resource_fixture import SOURCE, build
from experiments.hera.h2_9_2.run import DESIGN
from experiments.hera.h2_10.run import decisions_only
from hera.catalog import CandidateCatalog, certified
from hera.ledger.indexed import IndexedResourceLedger
from hera.models import Unit
from hera.placement import JointPlacementOptimizer
from hera.resources.gpu_equivalence import gpu_class
from hera.scheduler.incremental_fragmentation import DemandIndex
from hera.search.placement import PlacementTemplate


def candidate_at(state, template, job, node, cards=None):
    if cards is None:
        return resource_replay.instance_on(state, template, job, node)
    group, = template.plan.gpu.groups
    placement = PlacementTemplate(((group.role, node.node_id, cards),), ())
    return template.bind(job, placement.bind(template, state), state)


class H210Tests(TestCase):
    def setUp(self):
        self.spec = loads(DESIGN.read_text(encoding="utf-8"))["common"]
        self.inv, self.catalog, self.templates, self.works, self.trace = build(self.spec, "roomy")
        self.settings = search_settings("deterministic_replay")

    def pool(self, inventory=None, catalog=None, *, exact=False, limit=8):
        return probes(inventory or self.inv, catalog or self.catalog, replace(self.settings, exact_gpu_sets=exact),
                      limit_per_plan=limit, job_types=self.works.values())

    def loss(self, state, index, candidate, cap=64):
        report = JointPlacementOptimizer.evaluate(candidate.allocation, state)
        self.assertEqual(report.status, "PASS")
        return index.marginal_loss(candidate, report.claims, cap)[0]

    def test_swap_gpu_and_match_exact_after_commits_release_and_cache_updates(self):
        ledger = IndexedResourceLedger(self.inv)
        with ledger.read() as state:
            for i, plan in enumerate(("cpu-wide", "ram-wide", "cpu-wide")):
                candidate = candidate_at(state, self.templates[plan], self.trace[i].job, self.inv.nodes[i])
                ledger.reserve_and_commit(candidate.allocation, candidate.generation)

            grouped = DemandIndex(state, self.pool(), 8)
            complete = DemandIndex(state, self.pool(exact=True), 8)
            self.assertEqual(grouped.observe(), complete.observe())
            n3 = self.inv.nodes[3]
            singles = [candidate_at(state, self.templates["ram-fast"], self.trace[3].job, n3, (card,))
                       for card in n3.gpus]
            for candidate in singles:
                self.assertEqual(self.loss(state, grouped, candidate), self.loss(state, complete, candidate))
                self.assertEqual(self.loss(state, grouped, candidate), 0)
            self.assertGreaterEqual(grouped.cache.hits, 2)
            wide = candidate_at(state, self.templates["ram-wide"], self.trace[3].job, n3)
            self.assertEqual(self.loss(state, grouped, wide), 1)

            ledger.reserve_and_commit(singles[0].allocation, state.generation)
            self.assertEqual(self.loss(state, grouped, candidate_at(
                state, self.templates["ram-lean"], self.trace[6].job, n3), cap=0), None)
            self.assertEqual(grouped.last_loss_reason, "DEMAND_SYNC_LIMIT")
            first = grouped.observe()
            self.assertEqual(first, complete.observe())
            self.assertEqual(len(first.available), 2)
            for i, plan in ((4, "cpu-lean"), (6, "ram-lean")):
                peer = candidate_at(state, self.templates[plan], self.trace[i].job, n3)
                self.assertEqual(peer.allocation.placement.nodes[0].ranks[0].gpu_id, "n3/g1")
                self.assertEqual(self.loss(state, grouped, peer), self.loss(state, complete, peer))
            ledger.reserve_and_commit(peer.allocation, state.generation)
            self.assertEqual(len(grouped.observe().blocked), 2)
            self.assertEqual(grouped.observe(), complete.observe())
            ledger.release(peer.allocation.job.job_id)
            self.assertEqual(grouped.observe(), first)
            self.assertEqual(grouped.observe(), complete.observe())
        ledger.validate()

    def test_unequal_devices_and_explicit_gpu_placement_remain_distinct(self):
        a, b = self.inv.nodes[0].gpus
        b_small = replace(b, vram_capacity=certified(8 * 2**30, Unit.VRAM_BYTES, SOURCE))
        for altered in (b_small, replace(b, numa_id="numa1"), replace(b, pcie_link_id="pcie1"),
                        replace(b, sku="other")):
            self.assertNotEqual(gpu_class(a), gpu_class(altered))

        template = self.templates["cpu-lean"]
        for cards, restrict in (((a, b_small), False), ((a, b), True)):
            n0 = replace(self.inv.nodes[0], gpus=cards)
            inventory = replace(self.inv, nodes=(n0,))
            ledger = IndexedResourceLedger(inventory)
            with ledger.read() as state:
                cpu_job = self.trace[4].job
                fixed = candidate_at(state, template, cpu_job, n0, (a,))
                placement = fixed.allocation.placement.placement_id
                profile = replace(template, allowed_placements=frozenset({placement})) if restrict else template
                catalog = CandidateCatalog((profile,))
                work = (cpu_job.workload,)
                observed = DemandIndex(state, probes(inventory, catalog, self.settings, limit_per_plan=8,
                                                      job_types=work), 8)
                complete = DemandIndex(state, probes(inventory, catalog, replace(self.settings, exact_gpu_sets=True),
                                                      limit_per_plan=8, job_types=work), 8)
                trial = candidate_at(state, self.templates["ram-fast"], self.trace[3].job, n0, (a,))
                self.assertEqual(self.loss(state, observed, trial), 1)
                self.assertEqual(self.loss(state, observed, trial), self.loss(state, complete, trial))
                ledger.reserve_and_commit(trial.allocation, state.generation)
                self.assertEqual(len(observed.observe().blocked), 1)
                self.assertEqual(observed.observe(), complete.observe())

    def test_truncated_coverage_never_labels_all_alternatives_blocked(self):
        catalog = CandidateCatalog((self.templates["cpu-lean"],))
        demand = self.works["cpu-heavier"]
        pool = probes(self.inv, catalog, self.settings, limit_per_plan=1, job_types=(demand,))
        probe, = pool
        self.assertIn("TOP_M_NODES", probe.coverage_gaps)
        ledger = IndexedResourceLedger(self.inv)
        with ledger.read() as state:
            index = DemandIndex(state, pool, 8)
            ns = probe.alternatives[0].allocation.placement.nodes[0].node_id
            node = state.resource_maps[0][ns]
            trial = candidate_at(state, self.templates["ram-wide"], self.trace[1].job, node)
            self.assertIsNone(self.loss(state, index, trial))
            self.assertEqual(index.last_loss_reason, "DEMAND_COVERAGE_UNKNOWN")
            ledger.reserve_and_commit(trial.allocation, state.generation)
            self.assertEqual(index.observe().unknown, (probe.label,))
            self.assertEqual(index.observe().blocked, ())

    def test_fallback_respects_candidate_round_and_clock_limits(self):
        entry = self.trace[0]
        active = {entry.job.job_id: entry}
        offers = {entry.kind: {1: {"id": "cpu-fast"}, 2: {"id": "cpu-wide"}}}
        decision = {"job": entry.job.job_id, "status": "REJECTED_HARD_GATE",
                    "offered_nodes": [2, 2], "offered_plan": ["cpu-wide"]}

        def refuse(*args):
            return {"status": "REJECTED_GPU_SLOTS"}, None

        for cfg, checks, reason, job_hits in (
            (FallbackConfig(6, 24, 0), 0, "ROUND_TIME", []),
            (FallbackConfig(6, 1, 8), 1, "ROUND_CHECKS", []),
            (FallbackConfig(1, 24, 8), 1, None, [entry.job.job_id]),
        ):
            accepted = {}
            starts, trace = feasible_fallback(cfg, [decision], active, accepted, offers, (0, 1, 2, 3),
                                               refuse, clock=lambda: 0)
            self.assertEqual((trace["checks"], trace["round_exhaustion"], trace["job_limit_hits"]),
                             (checks, reason, job_hits))
            self.assertEqual(starts, [])
            self.assertEqual(accepted, {})

    def test_sampling_caps_and_off_diagnostics_have_equal_decisions(self):
        with patch.object(resource_replay, "probe_pending", side_effect=AssertionError("unexpected diagnostic scan")):
            off = resource_replay.run(self.spec, "cpu-tight", "hera")
        full = resource_replay.run(self.spec, "cpu-tight", "hera", diagnostics="full")
        caps = SampleLimits(210, 1, 2, 5, 4)
        sample = resource_replay.run(self.spec, "cpu-tight", "hera", diagnostics="sampled", sample_limits=caps)
        self.assertEqual(decisions_only(off), decisions_only(full))
        self.assertEqual(decisions_only(off), decisions_only(sample))
        self.assertEqual(off["diagnostics"]["records"], 0)
        self.assertEqual(off["timing"]["diagnostics_wall_ns"], 0)
        self.assertEqual(sample["diagnostics"]["records"], 5)
        for row in sample["rounds"]:
            for phase in ("before", "after"):
                actual = Counter(record["job"] for record in row.get(f"candidate_witnesses_{phase}", ()))
                self.assertLessEqual(len(actual), 1)
                self.assertTrue(all(count <= 2 for count in actual.values()))
        self.assertEqual(off["claims_at_end"], {})
