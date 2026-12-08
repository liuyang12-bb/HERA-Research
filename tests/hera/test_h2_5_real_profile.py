"""CPU-only regressions for H2.5 identity, evidence and real-profile admission."""

import copy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.hera.h2_5.profiles import COLLECTOR,METRICS,bind,metric,stat,validate
from experiments.hera.h2_5.real_adapter import RealProfileAdapter
from experiments.hera.h2_5.run_replay import DESIGN,build_trace,report_checks
from hera.models.workload import identity
from experiments.hera.h2_3.fixtures import policies
from experiments.hera.h2_4.run_replay import POLICIES, run_policy


DEVICE_UUID = "GPU-00000000-0000-0000-0000-000000000001"


def profile(name="resnet-base",model="resnet18_cifar",repeat=0,phase="SOLO",quota=4000,mem=4096):
    """Unit test only. No part of this profile is an observed training record."""
    controls = {"cpu_value":quota,"cpu_unit":"windows_job_cycle_basis_points","memory_limit_bytes":mem*2**20,
                "memory_kind":"windows_job_commit_limit"}
    raw = {
        "schema_version":1,"data_class":"MEASURED_TRAINING","run_id":f"unit-{phase}-{name}-{repeat}","phase":phase,
        "repeat_index":repeat,"seed":repeat,"steady_start_unix_ns":1_000_000_000,"steady_end_unix_ns":2_000_000_000,
        "evidence":{"collector":COLLECTOR,"collector_sha256":"0"*64,
                    "started_at_utc":"2026-01-01T00:00:00+00:00","finished_at_utc":"2026-01-01T00:00:01+00:00"},
        "workload":{"model":model,"workloads_sha256":"1"*64,
                    "dataset":{"dataset":"UNIT_TEST_FIXTURE","split":"train"},
                    "sample_order":"test only","dtype":"float32","semantics":"test only","optimizer":"SGD"},
        "device":{"sku":"UNIT_TEST_GPU","uuid":DEVICE_UUID,"driver":"fixture","driver_model":"fixture",
                  "vram_capacity_bytes":6144*2**20,"vram_free_bytes_before_context":6000*2**20,"count":1},
        "plan":{"name":name,"global_batch":32,"microbatch":16,"accumulation":2,"workers":0,"pin_memory":False,
                "allocator_limit_bytes":1536*2**20,"controls":controls},
        "environment":{"host_label":"unit-host","os":"Windows","os_version":"fixture","python":"fixture",
                       "cpu_affinity":[0,1,2,3],"logical_cpus":16,"host_ram_bytes":16*2**30,
                       "torch":"fixture","torchvision":"fixture","cuda":"fixture","cudnn":None,
                       "numpy":"fixture","psutil":"fixture","cohost":None if phase!="CONCURRENT" else {
                           "id":"fixture","configurations":[name,"other"],
                           "memory_limit_bytes":5000*2**20,"mode":"SAME_PHYSICAL_GPU_TIMESHARING",
                       }},
        "steps":[{"step_seconds":.5,"loss":1.1,"h2d_seconds":.01,"gpu_training_seconds":.2,"pinned_microbatch_bytes":0},
                 {"step_seconds":.5,"loss":1.0,"h2d_seconds":.01,"gpu_training_seconds":.2,"pinned_microbatch_bytes":0}],
        "samples":[{"offset_seconds":t,"trainer_rss_bytes":None,"process_tree_rss_bytes":None,"interval_cpu_cores":None,
                    "device_gpu_busy_percent":None} for t in (0,.5)],
    }
    raw["metrics"] = {
        group:{name:metric(None,unit[0] if isinstance(unit,tuple) else unit,"FIXTURE","test only")
               for name,unit in fields.items()} for group,fields in METRICS.items()
    }
    observed = {
        "cpu":{"quota":(quota,controls["cpu_unit"]),"dataloader_workers":(0,"workers")},
        "host_ram":{"memory_limit":(mem*2**20,"bytes"),"process_tree_rss_peak":(100*2**20,"bytes")},
        "gpu":{"allocator_limit":(1536*2**20,"bytes"),"vram_allocated_peak":(200*2**20,"bytes")},
        "performance":{"optimizer_step":(stat([.5,.5]),"seconds_per_optimizer_step"),
                       "parameter_delta_l2":(.03,"l2"),"wall":(1,"seconds")},
    }
    for group,fields in observed.items():
        for key,(value,unit) in fields.items():
            raw["metrics"][group][key] = metric(value,unit,"FIXTURE","test only")
    raw["repeat_id"] = identity("h2.5-repeat",1,raw["run_id"],repeat,repeat)
    raw["binding"] = bind(raw).keys()
    return raw


class TemporaryProfiles(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def adapter(self,*records):
        archive = Path(self.tmp.name)/"profiles.jsonl.gz"
        with gzip.open(archive,"wt",encoding="utf-8") as f:
            for data in records:
                f.write(json.dumps(data)+"\n")
        return RealProfileAdapter([archive])

    def test_schema_and_identity_are_validated(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is an optional CPU-only schema validator")
        spec = DESIGN.with_name("profile.schema.json")
        schema = json.loads(spec.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        row = profile()
        jsonschema.validate(row,schema)
        validate(row)

    def test_wrong_gpu_uuid_invalidates_placement(self):
        row = profile()
        row["device"]["uuid"] = "GPU-00000000-0000-0000-0000-000000000002"
        with self.assertRaisesRegex(ValueError,"identity mismatch"):
            validate(row)

    def test_modified_batch_or_dataset_invalidates_workload(self):
        for parts,value in ((("plan","global_batch"),64),(("workload","dataset"),{"dataset":"another"})):
            row = profile()
            row[parts[0]][parts[1]]=value
            with self.assertRaises(ValueError):
                validate(row)

    def test_aggregates_repeats_but_separates_phases(self):
        a,b,co = profile(),profile(repeat=1),profile(phase="CONCURRENT")
        items = self.adapter(a,b,co).groups
        self.assertEqual({item.phase:len(item.records) for item in items},{"SOLO":2,"CONCURRENT":1})
        solo = next(item for item in items if item.phase=="SOLO")
        timing = solo.metric_summary("performance","optimizer_step")
        self.assertEqual(timing["statistics"],stat([.5,.5]))

    def test_duplicate_repeat_is_rejected(self):
        row = profile()
        duplicate = copy.deepcopy(row)
        duplicate["run_id"] += "-changed"
        duplicate["repeat_id"] = identity("h2.5-repeat",1,duplicate["run_id"],0,0)
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.adapter(row,duplicate)

    def test_unmeasured_value_is_not_zero(self):
        row = profile()
        row["metrics"]["host_ram"]["numa"]["value"]=0
        with self.assertRaisesRegex(ValueError,"UNKNOWN"):
            validate(row)

    def test_sku_or_uuid_mismatch_never_reuses_profile(self):
        adapter = self.adapter(profile())
        self.assertFalse(adapter.query(gpu_sku="wrong",gpu_uuid=DEVICE_UUID))
        self.assertFalse(adapter.query(gpu_sku="UNIT_TEST_GPU",gpu_uuid="wrong"))

    def test_observations_only_never_turn_watermarks_into_hard_bounds(self):
        adapter = self.adapter(profile(),profile("mobile-base","mobilenet_v2_cifar"))
        design = json.loads(DESIGN.read_text(encoding="utf-8"))
        trace = build_trace(adapter,adapter.groups,design,None,design["traces"][0],strict=True)
        _,checks = report_checks(trace)
        self.assertEqual({item["hard_status"] for rows in checks.values() for item in rows},{"UNKNOWN"})
        self.assertEqual({item["iteration_seconds"] for rows in checks.values() for item in rows},{.5})

    def test_fixture_keeps_compatible_plans_when_cpu_cap_is_small(self):
        adapter = self.adapter(profile(),profile("resnet-cpu10",quota=1000),profile("mobile-cpu10","mobilenet_v2_cifar",quota=1000))
        design = json.loads(DESIGN.read_text(encoding="utf-8"))
        trace = build_trace(adapter,adapter.groups,design,design["scenarios"][1],design["traces"][0],strict=False)
        _,checks = report_checks(trace)
        self.assertEqual({item["configuration"]:item["hard_status"] for rows in checks.values() for item in rows},
                         {"resnet-base":"FAIL","resnet-cpu10":"PASS","mobile-cpu10":"PASS"})
        allowed = [item for rows in checks.values() for item in rows if item["hard_status"]=="PASS"]
        self.assertTrue(all(item["cpu_demand"]["value"]==1600 for item in allowed))

    def test_all_policies_respect_unmeasured_admission_and_single_gpu_release(self):
        adapter = self.adapter(profile(),profile("mobile-base","mobilenet_v2_cifar"))
        design = json.loads(DESIGN.read_text(encoding="utf-8"))
        for strict in (True,False):
            trace = build_trace(adapter,adapter.groups,design,design["scenarios"][0],design["traces"][0],strict=strict)
            expected,_ = report_checks(trace)
            for name in POLICIES:
                run = run_policy(trace,name,policies()["HeraJoint"],expected)
                self.assertEqual(run["termination"],"BLOCKED" if strict else "COMPLETE")
                self.assertEqual(run["metrics"]["completed_jobs"],0 if strict else 2)
                if strict:
                    self.assertIsNone(run["metrics"]["complete_mean_jct_seconds"])
                else:
                    self.assertEqual(sorted(job["wait_seconds"] for job in run["jobs"]),[0,15])
