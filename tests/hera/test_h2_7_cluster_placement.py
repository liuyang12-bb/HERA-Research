"""H2.7 regression coverage for explicit simulation and fair initial placement."""

from dataclasses import replace
import json
import unittest

from hera.models import Unit

from experiments.hera.h2_7.long_window import blocks
from experiments.hera.h2_7.metrics import _bootstrap
from experiments.hera.h2_7.model import DESIGN, calibrate, exact, read_groups, snapshot
from experiments.hera.h2_7.policies import VisiblePlan
from experiments.hera.h2_7.replay import Case, Inputs, execute, structural_check
from experiments.hera.h2_7.run import choice_signature, strict_reference


class ClusterPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = json.loads(DESIGN.read_text(encoding="utf-8"))
        cls.groups = read_groups(cls.cfg)
        cls.curves = calibrate(cls.groups,cls.cfg)
        cls.case = Case("test","mixed","low", cls.cfg["development_seed"])

    def restrict_cpu(self, value):
        inventory,_ = snapshot(self.cfg,self.curves,self.case.condition)
        nodes = tuple(replace(n,cpu_capacity=exact(Unit.MILLICORES,value,n.source)) for n in inventory.nodes)
        return replace(inventory,nodes=nodes)

    def test_physical_records_stay_unknown_and_simulated_quota_preserves_rate(self):
        self.assertTrue(all(row["status"]=="UNKNOWN" for row in strict_reference(self.cfg,self.groups)))
        for curve in self.curves:
            original = curve.observation
            rate = original.profile["plan"]["controls"]["cpu_value"]
            self.assertEqual(curve.cpu,min(rate*16//10,8000))
            self.assertNotEqual(curve.plan.plan_id,original.binding.plan.plan_id)
            self.assertEqual(curve.plan.workload.key,original.binding.plan.workload.key)

    def test_shared_candidate_coverage_and_physical_gpu_provenance(self):
        checked = structural_check(self.cfg,self.curves,self.case)
        self.assertSetEqual(set(checked["host_contention_witnesses"]),{"CPU","HOST_RAM"})
        inp = Inputs(self.cfg,self.curves,self.case,count=2)
        for owner,pool in inp.pools.items():
            self.assertEqual(len(pool.options),24)
            self.assertEqual(len({e.placement_key for e in pool.options}),4)
        for place in inp.catalog.positions.values():
            self.assertTrue(place["physical_gpu_uuid"].startswith("GPU-"))
            self.assertNotEqual(place["physical_placement_id"],place["modeled_placement_id"])

    def test_fastest_and_knee_both_fall_back_under_shared_cpu_gate(self):
        inventory = self.restrict_cpu(1600)
        inp = Inputs(self.cfg,self.curves,self.case,count=3,inventory_override=inventory)
        for policy in ("FastestFeasible","KneeBestFit","HERA"):
            metrics,rows,log = execute(inp,self.cfg,policy)
            self.assertEqual(metrics["completed"],3)
            self.assertTrue(all(j["configuration"].endswith("w2-q1000") for j in rows))
            self.assertTrue(all(value<=1 for name,value in log["peak_ledger_reservations"].items() if name.startswith("GPU_SLOT/")))

    def test_arrived_queue_and_holdout_are_separate_inputs(self):
        held = calibrate(self.groups,self.cfg,heldout=True)
        for c in held:
            shown = {r["repeat_index"] for r in c.calibration_rows}
            self.assertNotIn(self.cfg["timing"]["hidden_repeat_index"],shown)
            visible = VisiblePlan(c.model,c.configuration,c.plan,c.seconds,c.cpu,c.ram)
            self.assertFalse(hasattr(visible,"execution_seconds"))
            self.assertFalse(hasattr(visible,"observation"))
        one = Inputs(self.cfg,held,self.case,count=1)
        later = Inputs(self.cfg,held,self.case,count=8)
        signatures = []
        for inp in (one,later):
            _,jobs,log = execute(inp,self.cfg,"HERA")
            self.assertEqual(log["decisions"][0]["decisions"][0]["context"]["visible_waiting_jobs"],[])
            signatures.append(choice_signature(jobs[:1],1))
        self.assertEqual(*signatures)

    def test_complete_and_blocked_cohorts_cannot_share_a_jct(self):
        blocked = Inputs(self.cfg,self.curves,self.case,count=4,inventory_override=self.restrict_cpu(1000))
        metrics,rows,_ = execute(blocked,self.cfg,"FastestFeasible")
        self.assertEqual(metrics["termination"],"BLOCKED")
        self.assertEqual(metrics["completion_rate"],0.)
        self.assertIsNone(metrics["mean_jct_seconds"])
        self.assertTrue(all(j["status"]=="BLOCKED" and j["jct_seconds"] is None for j in rows))

    def test_underestimated_demand_terminates_and_releases_without_completion(self):
        bad = tuple(replace(c,execution_rss=c.ram+1) for c in self.curves)
        inp = Inputs(self.cfg,bad,self.case,count=3)
        metrics,rows,log = execute(inp,self.cfg,"HERA")
        self.assertEqual(metrics["termination"],"EXECUTION_FAILURE")
        self.assertEqual(metrics["failures"],3)
        self.assertEqual(metrics["completed"],0)
        self.assertIsNone(metrics["makespan_seconds"])
        self.assertTrue(all("RAM_DEMAND_UNDERESTIMATED" in r["failure_reason"] for r in rows))
        self.assertEqual(sum(event[1]=="ResourceRelease" for event in log["events"]),3)

    def test_uniform_scaling_preserves_configuration_placement_and_event_times(self):
        fast = replace(self.case,load="high")
        for policy in ("FastestFeasible","KneeBestFit","HERA"):
            signatures = []
            for factor in (1,10,100):
                inp = Inputs(self.cfg,self.curves,replace(fast,scale=factor),count=7)
                metrics,jobs,_ = execute(inp,self.cfg,policy)
                self.assertEqual(metrics["completion_rate"],1.)
                signatures.append(choice_signature(jobs,factor))
            self.assertEqual(signatures[0],signatures[1])
            self.assertEqual(signatures[0],signatures[2])

    def test_bootstrap_keeps_condition_repeats_paired_by_seed(self):
        rows = [{"seed":seed,"change":sign*seed} for seed in (1,3,5) for sign in (-1,1)]
        estimate = _bootstrap(rows,"change",{"seed":4,"draws":200,"level":.95})
        self.assertEqual(estimate["interval"],[0.,0.])
        self.assertEqual(estimate["seed_clusters"],3)

    def test_long_window_blocks_include_last_partial_block(self):
        records = [{"step_seconds":x+1,"loader_wait_seconds":.1} for x in range(23)]
        result = blocks(records,20)
        self.assertEqual([(b["first_step"],b["last_step"]) for b in result],[(1,20),(21,23)])
        self.assertEqual([b["mean_step_seconds"] for b in result],[10.5,22.])


if __name__ == "__main__":
    unittest.main()
