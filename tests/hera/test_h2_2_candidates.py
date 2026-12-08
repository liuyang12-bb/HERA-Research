"""Candidate binding and placement regressions using declared synthetic evidence."""

from dataclasses import replace
from pathlib import Path
import unittest

from experiments.hera.h2_2.fixtures import (
    FALLBACK, FAST, FLEX, GANG, NETWORK, OFFLOAD, SOURCE, build_job, certified, inventory,
)
from hera.candidates import CandidateGenerator, EvidenceCatalog, GeneratedCandidate, PlacementEvidence
from hera.ledger import NodeResourceLedger
from hera.models import BatchSemantics, EvidenceStatus, GPUConfiguration, ResourceEvidence, Unit
from hera.placement import JointPlacementOptimizer, LinkRoute, PlacementIntent
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter
from hera.resources import FeasibilityStatus, ResourceKind


ROOT = Path(__file__).resolve().parents[2]


class CandidatePlacementTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = inventory()
        self.generator = CandidateGenerator(top_k=24, placements_per_plan=24, search_budget=128)
        self.optimizer = JointPlacementOptimizer()

    def options(self, *recipes, name="example"):
        job, catalog, evidence = build_job(name, recipes, self.snapshot)
        selected = self.generator.generate(job, catalog, self.snapshot, evidence)
        return job, catalog, evidence, selected.options

    def check(self, option, status, code=None, snapshot=None):
        report = self.optimizer.evaluate(option.allocation, snapshot or self.snapshot)
        self.assertEqual(report.status, status)
        if code is not None:
            self.assertIn(code, {check.code for check in report.checks})
        return report

    def test_stable_ids_for_catalog_reordering(self):
        job, catalog, evidence, options = self.options(FLEX, FAST)
        actual = self.generator.generate(job, reversed(catalog), self.snapshot, evidence)
        self.assertEqual(tuple(c.candidate_id for c in options), tuple(c.candidate_id for c in actual.options))

    def test_duplicate_plans_are_deduplicated(self):
        job, catalog, evidence, options = self.options(FLEX)
        duplicate = self.generator.generate(job, catalog * 2, self.snapshot, evidence)
        self.assertEqual(duplicate.options, options)
        self.assertEqual(duplicate.total_before_top_k, len(options))

    def test_top_k_preserves_plan_diversity_before_second_placement(self):
        job, catalog, evidence, _ = self.options(FLEX, FAST)
        generator = CandidateGenerator(top_k=2, placements_per_plan=24, search_budget=128)
        result = generator.generate(job, catalog, self.snapshot, evidence)
        self.assertEqual(len(result.options), 2)
        self.assertEqual(len({option.allocation.plan.plan_id for option in result.options}), 2)
        self.assertGreater(result.total_before_top_k, 2)
        self.assertTrue(result.search_limited)

    def test_absent_requirements_stay_unknown(self):
        job, catalog, _, _ = self.options(FLEX)
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog())
        self.assertTrue(pool.options)
        for candidate in pool.options:
            self.assertIsNone(candidate.iteration_seconds)
            self.check(candidate, FeasibilityStatus.UNKNOWN)
            self.assertEqual(candidate.allocation.requirements.cpu[0].reserved.status, EvidenceStatus.UNKNOWN)

    def test_equivalent_records_keep_both_sources(self):
        job, catalog, evidence, options = self.options(FLEX)
        chosen = options[0]
        binding = chosen.allocation.requirements.binding
        row = evidence.resolve(SOURCE.system, binding.plan_id, binding.placement_id)[0]
        extra = replace(SOURCE, locator="fixture-replication")
        cpu = replace(row.requirements.cpu[0], reserved=replace(row.requirements.cpu[0].reserved, source=extra))
        duplicate = replace(row, requirements=replace(row.requirements, cpu=(cpu,)))
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog((row, duplicate)))
        actual = next(option for option in pool.options if extra in option.sources)
        self.assertEqual(actual.candidate_id, chosen.candidate_id)
        self.assertIn(SOURCE, actual.sources)

    def test_conflicting_bounds_are_not_selected(self):
        job, catalog, evidence, options = self.options(FLEX)
        picked = options[0]
        binding = picked.allocation.requirements.binding
        row = evidence.resolve(SOURCE.system, binding.plan_id, binding.placement_id)[0]
        cpu = replace(row.requirements.cpu[0], reserved=certified(Unit.MILLICORES, 1111))
        conflict = replace(row, requirements=replace(row.requirements, cpu=(cpu,)))
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog((row, conflict)))
        actual = next(option for option in pool.options if option.allocation.placement == picked.allocation.placement)
        self.assertIn("Conflicting", actual.ambiguity)
        self.assertIsNone(actual.iteration_seconds)
        self.check(actual, FeasibilityStatus.UNKNOWN)

    def test_evidence_is_not_inherited_by_other_gpu_ids(self):
        job, catalog, evidence, options = self.options(FLEX)
        binding = options[0].allocation.requirements.binding
        rows = evidence.resolve(SOURCE.system, binding.plan_id, binding.placement_id)
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog(rows))
        self.assertEqual([c.candidate_id for c in pool.options if c.iteration_seconds], [options[0].candidate_id])

    def test_cross_namespace_record_does_not_bind(self):
        job, catalog, _, options = self.options(FLEX)
        picked = options[0]
        row = PlacementEvidence("unrelated-profile", picked.allocation.requirements, picked.prediction)
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog((row,)))
        self.assertTrue(all(c.iteration_seconds is None for c in pool.options))

    def test_plan_change_requires_new_requirements(self):
        job, catalog, evidence, options = self.options(FLEX, FALLBACK)
        flex = next(option for option in options if option.allocation.plan.strategy == "flex")
        bind = flex.allocation.requirements.binding
        rows = evidence.resolve(SOURCE.system, bind.plan_id, bind.placement_id)
        pool = self.generator.generate(job, catalog, self.snapshot, EvidenceCatalog(rows))
        self.assertTrue(all(option.iteration_seconds is None for option in pool.options
                            if option.allocation.plan.strategy == "fallback"))

    def test_workload_mismatch_omits_candidate(self):
        job, _, _, _ = self.options(FLEX, name="owner-a")
        _, other, evidence, _ = self.options(FLEX, name="owner-b")
        self.assertFalse(self.generator.generate(job, other, self.snapshot, evidence).options)

    def test_different_optimizer_batch_sizes_are_rejected(self):
        job, catalog, evidence, _ = self.options(FLEX)
        plan = replace(catalog[0].plan, batch=BatchSemantics(16, 8, 2))
        with self.assertRaisesRegex(ValueError, "global optimizer-step"):
            self.generator.generate(job, (*catalog, replace(catalog[0], plan=plan)), self.snapshot, evidence)

    def test_mismatched_prediction_binding_is_rejected(self):
        _, _, _, options = self.options(FLEX)
        with self.assertRaises(ValueError):
            GeneratedCandidate(options[0].allocation, options[1].prediction, ())

    def test_gpu_ids_and_ranks_are_unique_in_gang(self):
        _, _, _, options = self.options(NETWORK)
        for candidate in options:
            nodes = candidate.allocation.placement.nodes
            self.assertEqual({node.node_id for node in nodes}, {"a-rich", "b-compact"})
            ranks = [rank for node in nodes for rank in node.ranks]
            self.assertEqual(len({rank.gpu_id for rank in ranks}), 2)
            self.assertEqual({rank.rank for rank in ranks}, {0, 1})
            self.check(candidate, FeasibilityStatus.PASS)

    def test_gpu_sku_isolation_in_heterogeneous_inventory(self):
        _, _, _, options = self.options(FAST)
        self.assertTrue(options)
        for candidate in options:
            placement = candidate.allocation.placement
            self.assertEqual({node.node_id for node in placement.nodes}, {"c-accelerated"})
            self.assertEqual(candidate.allocation.plan.gpu.skus, {"A100"})

    def test_mixed_sku_is_dropped(self):
        _, catalog, _, _ = self.options(NETWORK)
        option = catalog[0]
        first, second = option.plan.gpu.groups
        mixed = replace(option.plan, gpu=GPUConfiguration((first, replace(second, sku="A100")), "mixed"))
        result = self.optimizer.propose(mixed, self.snapshot, option.intent, limit=24, search_budget=128)
        self.assertEqual(result.placements, ())

    def test_allocated_gpu_is_excluded_from_new_search(self):
        _, catalog, _, options = self.options(FLEX)
        ledger = NodeResourceLedger(self.snapshot)
        lease = ledger.reserve(options[0].allocation, self.snapshot.generation)
        occupied = options[0].allocation.placement.nodes[0].ranks[0].gpu_id
        search = self.optimizer.propose(catalog[0].plan, ledger.snapshot(), catalog[0].intent,
                                        limit=24, search_budget=128)
        self.assertTrue(search.placements)
        self.assertNotIn(occupied, {rank.gpu_id for place in search.placements
                                    for node in place.nodes for rank in node.ranks})
        ledger.rollback(lease.lease_id)

    def test_search_budget_reports_truncation(self):
        _, catalog, _, _ = self.options(NETWORK)
        search = self.optimizer.propose(catalog[0].plan, self.snapshot, catalog[0].intent,
                                        limit=24, search_budget=1)
        self.assertEqual(search.explored_branches, 1)
        self.assertTrue(search.budget_reached)

    def test_numa_peak_is_checked_within_node(self):
        _, _, _, options = self.options(FAST)
        report = self.check(options[0], FeasibilityStatus.FAIL, "CAPACITY_EXCEEDED")
        failed = [check for check in report.checks if check.status == FeasibilityStatus.FAIL]
        self.assertTrue(any(check.subject.startswith("HOST_RAM/c-accelerated/") for check in failed))
        self.assertTrue(self.optimizer.gpu_visible(options[0].allocation, self.snapshot))

    def test_gang_checks_each_node_capacity(self):
        _, _, _, options = self.options(GANG)
        compact = next(c for c in options if c.placement_key[0][0] == "b-compact")
        report = self.check(compact, FeasibilityStatus.FAIL)
        self.assertIn("HOST_RAM/b-compact", {check.subject for check in report.checks
                                            if check.status == FeasibilityStatus.FAIL})

    def test_offload_uses_pcie_bound_to_device(self):
        _, _, _, options = self.options(OFFLOAD)
        for option in options:
            node = option.allocation.placement.nodes[0]
            self.assertEqual(option.allocation.placement.link_ids, (f"pcie-{node.node_id}",))
            report = self.check(option, FeasibilityStatus.PASS)
            self.assertTrue(any(claim.key.kind == ResourceKind.BANDWIDTH for claim in report.claims))

    def test_pcie_pool_excess_returns_fail(self):
        _, _, _, options = self.options(OFFLOAD)
        original = options[0]
        requirements = original.allocation.requirements
        bw = replace(requirements.bandwidth[0], rate=certified(Unit.BYTES_PER_SECOND, 6_000_000_000))
        allocation = replace(original.allocation, requirements=replace(requirements, bandwidth=(bw,)))
        self.check(replace(original, allocation=allocation), FeasibilityStatus.FAIL, "CAPACITY_EXCEEDED")

    def test_zero_network_claim_does_not_authorize_gang(self):
        _, _, _, options = self.options(NETWORK)
        original = options[0]
        requirements = original.allocation.requirements
        bw = replace(requirements.bandwidth[0], rate=certified(Unit.BYTES_PER_SECOND, 0))
        allocation = replace(original.allocation, requirements=replace(requirements, bandwidth=(bw,)))
        self.check(replace(original, allocation=allocation), FeasibilityStatus.UNKNOWN, "GANG_NETWORK_UNVERIFIED")

    def test_disconnected_network_binding_is_unknown(self):
        _, _, _, options = self.options(NETWORK)
        links = tuple(replace(link, node_ids=("a-rich",)) if link.link_id == "net-ab" else link
                      for link in self.snapshot.links)
        self.check(options[0], FeasibilityStatus.UNKNOWN, "GANG_NETWORK_UNVERIFIED",
                   snapshot=replace(self.snapshot, links=links))

    def test_strict_numa_records_intent_for_all_ranks(self):
        _, catalog, _, _ = self.options(FLEX)
        search = self.optimizer.propose(catalog[0].plan, self.snapshot, PlacementIntent(local_numa_required=True),
                                        limit=24, search_budget=128)
        self.assertTrue(all(rank.local_numa_required for place in search.placements
                            for node in place.nodes for rank in node.ranks))

    def test_invalid_routes_do_not_silently_deduplicate_nodes(self):
        with self.assertRaises(ValueError):
            LinkRoute(("a-rich", "a-rich"), ("net-ab",))


class PublicProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arena = ArenaProfileAdapter(ROOT)
        cls.rubick = RubickProfileAdapter(ROOT)

    def test_arena_keeps_native_parallelism_and_gpu(self):
        rows = self.arena.query("wide_resnet_1B_512", placement="2_a100_2_n_2_d", parallelism=(2, 2, 1))
        chosen, = CandidateGenerator.project(rows)
        self.assertEqual(chosen.profile.parallelism_kind, "ARENA_PP_DP_MP")
        self.assertEqual(chosen.profile.gpu_sku, "a100")
        self.assertAlmostEqual(chosen.profile.prediction.iteration_time.value, 17.009309177378533)

    def test_rubick_projection_preserves_cpu_threads_as_uncertified_quota(self):
        rows = self.rubick.query("llama7b_bsz16", placement="1", raw_plan="zero-offload+gc", cpu_threads_per_gpu=4)
        chosen, = CandidateGenerator.project(rows)
        self.assertEqual(chosen.profile.cpu_threads_per_gpu.value, 4)
        self.assertIsNone(chosen.profile.cpu_requirement.demand(Unit.MILLICORES))
        self.assertIsNone(chosen.profile.host_ram_requirement.demand(Unit.RAM_BYTES))
        self.assertIsNone(chosen.profile.prediction.plan_id)
        self.assertFalse(hasattr(chosen, "allocation"))

    def test_archive_duplicates_keep_sources_independent_of_input_order(self):
        row, = self.rubick.query("llama7b_bsz16", placement="1", raw_plan="zero-offload+gc", cpu_threads_per_gpu=4)
        source = replace(row.source, locator="replication.csv:80")
        copy = replace(row, source=source, ambiguous_latency=True)
        first, = CandidateGenerator.project((row, copy))
        second, = CandidateGenerator.project((copy, row))
        self.assertEqual(first, second)
        self.assertEqual(len(first.sources), 2)
        self.assertTrue(first.profile.ambiguous_latency)

    def test_archive_namespaces_do_not_merge_same_plan_alias(self):
        row, = self.rubick.query("llama7b_bsz16", placement="1", raw_plan="zero-offload+gc", cpu_threads_per_gpu=4)
        copy = replace(row, source=replace(row.source, system="other-catalog"))
        self.assertEqual(len(CandidateGenerator.project((row, copy))), 2)

    def test_archive_top_k_is_deterministic(self):
        rows = self.arena.query("wide_resnet_1B_512", node_count=2)
        self.assertEqual(CandidateGenerator.project(rows, top_k=4),
                         CandidateGenerator.project(reversed(rows), top_k=4))
