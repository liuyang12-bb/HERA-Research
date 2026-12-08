"""CPU-only checks for H2.6 experiment accounting, pressure guards and evidence modes."""

from argparse import Namespace
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.hera.h2_5.real_adapter import RealProfileAdapter
from experiments.hera.h2_6.analyze import outcome,paired_contrasts,percentile
from experiments.hera.h2_6.collect import DESIGN,specs
from experiments.hera.h2_6.pressure import MIB,active_ballast
from experiments.hera.h2_6.run_replay import ESTIMATE_KEYS,_key,empirical,trace_case,validations
from experiments.hera.h2_6.shared_context import SUPPLEMENT,schedule
from hera.models import EvidenceStatus,Unit
from test_h2_5_real_profile import profile


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design=json.loads(DESIGN.read_text(encoding="utf-8"))

    def test_frozen_independent_repeat_counts(self):
        actual={}
        for name in "ABC":
            groups=list(specs(Namespace(experiment=name,host_label="fixture"),self.design))
            rows=[trial for trials,_ in groups for trial in trials]
            self.assertEqual(len(rows),len({trial["id"] for trial in rows}))
            actual[name]=len(rows)
        self.assertEqual(actual,{"A":60,"B":15,"C":40})

    def test_supplement_retains_primary_pressure_floor_in_all_conditions(self):
        spec=json.loads(SUPPLEMENT.read_text(encoding="utf-8"))
        self.assertEqual(spec["minimum_available_mib"],self.design["host_minimum_available_mib"])
        self.assertEqual(spec["repeats"],5)
        cases={(x["cpu_threads"],x["ram_mib"]) for x in spec["conditions"]}
        self.assertEqual(cases,{(0,0),(6,0),(0,64),(6,64)})
        for n in range(spec["repeats"]):
            self.assertEqual({x["name"] for x in schedule(spec,n)},{x["name"] for x in spec["conditions"]})

    def test_physical_guard_rejects_ballast_before_allocation(self):
        memory=Namespace(available=1300*MIB)
        with patch("psutil.virtual_memory",return_value=memory),patch(
            "mmap.mmap",side_effect=AssertionError("unsafe allocation was attempted")
        ):
            with self.assertRaises(MemoryError),active_ballast(32,1280,352):
                pass

    def test_ballast_touches_pages(self):
        memory=Namespace(available=4096*MIB)
        with patch("psutil.virtual_memory",return_value=memory),active_ballast(1,1280,352) as plan:
            self.assertEqual(plan["page_count_written"]*plan["page_size_bytes"],MIB)
            self.assertEqual(plan["committed_bytes"],MIB)
            self.assertGreaterEqual(plan["available_after_touch_bytes"],plan["minimum_available_bytes"])

    def test_percentile_preserves_missingness(self):
        self.assertIsNone(percentile([], .95))
        self.assertEqual(percentile([12,1,5,6,0], .95),12)
        self.assertEqual(paired_contrasts([],self.design),
                         {"cpu_quota_paired":[],"loader_workers_paired":[],"ram_paired":[],
                          "cohost_individual_paired":[],"cohost_pair_timing":[],"cohost_factorial_interaction":[]})

    def test_failure_outcomes_keep_cuda_and_host_causes_distinct(self):
        self.assertEqual(outcome({"status":"FAILED","worker_output":
                                  "MemoryError: OS safety reserve reached during measured steps"}),"RAM_SAFETY_GUARD")
        self.assertEqual(outcome({"status":"FAILED","worker_output":
                                  "torch.OutOfMemoryError: CUDA out of memory"}),"CUDA_ALLOCATION_FAILURE")
        self.assertEqual(outcome({"status":"SUPERVISOR_FAILED","worker_output":"import error"}),"ACQUISITION_FAILURE")

    def test_untrusted_estimate_never_creates_a_bound(self):
        e=empirical(Unit.MILLICORES,1000,"uncertified_empirical")
        self.assertEqual(e.status,EvidenceStatus.ESTIMATED)
        self.assertIsNone(e.demand(Unit.MILLICORES))
        unknown=empirical(Unit.RAM_BYTES,None,"fixture_empirical")
        self.assertEqual(unknown.status,EvidenceStatus.UNKNOWN)
        self.assertIsNone(unknown.demand(Unit.RAM_BYTES))

    def test_h25_adapter_to_same_hard_gate_in_all_evidence_modes(self):
        records=(profile(),profile("mobile-base","mobilenet_v2_cifar"))
        with TemporaryDirectory() as folder:
            path=Path(folder)/"projection.jsonl.gz"
            with gzip.open(path,"wt",encoding="utf-8") as out:
                for row in records:
                    out.write(json.dumps(row)+"\n")
            groups=RealProfileAdapter((path,)).groups
        values=(1200,1000*MIB,400*MIB)
        estimates={_key(group.binding.keys()):{"demand":{
            name:{"estimated_reservation":value} for (name,_),value in zip(ESTIMATE_KEYS,values,strict=True)
        }} for group in groups}
        statuses={}
        options= self.design["E"]
        for mode in ("certified_only","uncertified_empirical","fixture_empirical","fixture_configured"):
            trace=trace_case(groups,estimates,options,options["scenarios"][1],options["orders"][0],0,mode)
            _,checked=validations(trace)
            statuses[mode]={candidate["hard_status"] for group in checked.values() for candidate in group}
        self.assertEqual(statuses,{"certified_only":{"UNKNOWN"},"uncertified_empirical":{"UNKNOWN"},
                                   "fixture_empirical":{"PASS"},"fixture_configured":{"FAIL"}})
