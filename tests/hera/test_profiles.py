"""Tests read published evidence from the HERA repository without importing GPU runtimes."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hera.models import EvidenceStatus, Unit
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter


ROOT = Path(__file__).resolve().parents[2]


class PublicProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arena = ArenaProfileAdapter(ROOT)
        cls.rubick = RubickProfileAdapter(ROOT)

    def test_arena_catalog_retains_states_and_original_keys(self):
        counts = Counter(row.record_status for row in self.arena.records())
        self.assertEqual(counts, {"EXACT": 327, "ESTIMATED": 2054, "UNKNOWN": 2406, "FAILED": 305})
        record, = self.arena.query("wide_resnet_1B_512", gpu_sku="a40",
                                   placement="2_a40_2_n_2_d", parallelism=(2, 2, 1))
        self.assertAlmostEqual(record.prediction.iteration_time.value, 22.55922238893383)
        self.assertEqual(record.prediction.iteration_time.unit, Unit.SECONDS_PER_STEP)
        self.assertEqual(record.prediction.iteration_time.status, EvidenceStatus.ESTIMATED)
        self.assertEqual(record.parallelism_kind, "ARENA_PP_DP_MP")
        self.assertIsNone(record.prediction.plan_id)
        self.assertEqual(record.cpu_requirement.status, EvidenceStatus.UNKNOWN)
        self.assertEqual(record.host_ram_requirement.status, EvidenceStatus.UNKNOWN)
        self.assertEqual(dict(record.source.query_key)["row_index"], "4")

    def test_no_arena_fallback_to_a_different_sku_or_model(self):
        self.assertEqual(self.arena.query("wide_resnet_1B_512", gpu_sku="a999"), ())
        self.assertEqual(self.arena.query("wide_resnet_1B_513"), ())

    def test_arena_failed_values_never_become_performance(self):
        rows = [p for p in self.arena.records() if p.record_status == EvidenceStatus.FAILED]
        self.assertTrue(rows)
        self.assertTrue(all(p.prediction.iteration_time.value is None for p in rows))
        self.assertTrue(any(dict(p.source.query_key)["sentinel"] == "inf" for p in rows))

    def test_arena_conflicting_rows_are_marked_instead_of_ranked(self):
        ambiguous = [row for row in self.arena.records() if row.ambiguous_latency]
        self.assertGreater(len(ambiguous), 0)
        self.assertTrue(all(row.record_status == EvidenceStatus.ESTIMATED for row in ambiguous))

    def test_rubick_threads_are_preserved_without_inventing_cpu_quota(self):
        rows = self.rubick.query("llama7b_bsz16", placement="1", raw_plan="zero-offload+gc")
        self.assertEqual({row.cpu_threads_per_gpu.value: row.prediction.iteration_time.value for row in rows},
                         {2: 66.0, 4: 46.0})
        self.assertTrue(all(row.gpu_sku is None and row.cpu_requirement.value is None
                            and row.host_ram_requirement.value is None for row in rows))
        self.assertTrue(all(row.record_status == EvidenceStatus.MEASURED for row in rows))
        self.assertTrue(all(row.prediction.throughput.value is None for row in rows))

    def test_rubick_excludes_requests_and_preserves_invalid_and_calibration_rows(self):
        counts = Counter(row.record_status for row in self.rubick.records())
        self.assertEqual(counts, {"MEASURED": 572, "FAILED": 4})
        calibration = [row for row in self.rubick.query("bert")
                       if row.batch_kind == "PROFILE_INPUT_BATCH"]
        self.assertEqual(len(calibration), 7)
        self.assertAlmostEqual(calibration[0].prediction.iteration_time.value, 0.157)
        self.assertTrue(all(row.prediction.throughput.value is None for row in calibration))
        self.assertEqual(self.rubick.query("llama7b_bsz16", gpu_sku="a40"), ())

    def test_adapters_reject_a_tampered_audit_csv(self):
        with TemporaryDirectory() as directory:
            filename = Path(directory) / ArenaProfileAdapter.path
            filename.parent.mkdir(parents=True)
            filename.write_text("unverified content", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "published digest"):
                ArenaProfileAdapter(directory)


if __name__ == "__main__":
    unittest.main()
