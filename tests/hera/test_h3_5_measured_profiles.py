"""CPU-only function tests. Fixture steps are never archived as measurement."""
from copy import deepcopy

import pytest
from jsonschema.exceptions import ValidationError

from experiments.hera.h2_5.collect import write_json
from experiments.hera.h3_5.collect import group_plan, shared_overlap
from experiments.hera.h3_5.historical import summarize
from experiments.hera.h3_5.profiles import PHASES, WORK, import_directory, source_config, validate_group
from experiments.hera.h3_5.replay import demonstration


def device(i=0, sku="fixture GPU", bus=None):
    return {"uuid":f"GPU-fixture-{i}", "pci_bus_id": bus or f"pci-{i}", "sku":sku, "driver":"fixture",
            "vram_capacity_bytes":6*2**30, "vram_free_bytes_before_context":5*2**30, "count":1}


def fake_worker(config, source, plan="normal", gpu=None):
    gpu = gpu or device()
    t = {name: {"monotonic_ns": stamp*10**9, "unix_ns": stamp*10**9}
         for name,stamp in zip(PHASES,(1,2,3,4,12,13),strict=True)}
    bp = config["windows_control"]["plans"][plan]["relative_child_basis_points"]
    parent = {"unit":"windows_job_cycle_basis_points", "requested_bp":4000, "readback_bp":4000,
              "commit_limit_bytes":6*2**30, "scope":"fixture-parent", "basis":"AMBIENT_JOB_CHAIN",
              "ambient_job_before_attach":True, "ambient_immediate_cpu_rate":{"flags":0,"raw_rate":0}}
    step = {"step_seconds":.2,"loss":1.0,"loader_wait_seconds":.1,"h2d_seconds":.01,
            "gpu_training_seconds":.06,"pinned_microbatch_bytes":0}
    sample = {"offset_seconds":0, "trainer_rss_bytes":500*2**20, "child_rss_bytes":0, "process_tree_rss_bytes":500*2**20,
              "available_bytes":2*2**30, "interval_cpu_cores":2.5, "device_gpu_busy_percent":60}
    return {"schema_version":1,"source_class":"MEASURED_TRAINING","group_id":f"{plan}-solo-r0","worker_id":"w0",
            "repeat":0,"seed":config["seeds"][0],"plan_name":plan,"scope":"SOLO","host_label":"fixture",
            "config_sha256":source["config_hash"],"collector_files":source["collector_files"],"dataset":source["dataset"],
            "workload":{k:config[k] for k in WORK},
            "device":{**gpu,"cuda_visible_devices":gpu["uuid"],"allocator_limit_bytes":config["allocator_guard_mib"]*2**20},
            "runtime":{**{k:config[k] for k in ("torch","torchvision","cuda","numpy","pillow")},
                       "python":"fixture", "psutil":"fixture","cudnn":1},
            "control":{"parent":parent,"child_requested_bp":bp,"child_readback_bp":bp,"unit":parent["unit"],
                       "affinity":list(range(8)),"effective_system_bp":None,"child_commit_limit_bytes":4*2**30},
            "semantics":{"sample_order":"ordered fixture","initial_state_sha256":"a"*64,"first_global_batch_sha256":"b"*64,
                         "ordered_samples":32*32,"parameter_delta_l2":.01},
            "steady_wall_s":8.0,"cpu":{"job_before":{"cpu_seconds":1},"job_after":{"cpu_seconds":17},
                                     "tree_cpu_seconds":16,"cpu_seconds_per_wall_second":2,
                                     "throttled_events":None,"throttled_seconds":None},
            "ram":{"job_commit_peak_bytes":900*2**20,"pinned_input_bytes":0,"pinned_total_bytes":None,
                   "numa":None,"input_pipeline":"fixture"},
            "gpu":{"allocated_peak_bytes":256*2**20,"reserved_peak_bytes":300*2**20,"per_process_device_vram_bytes":None},
            "phases":t,"warmup":[step]*2,"steps":[step]*30,"samples":[sample,{**sample,"offset_seconds":8}]}


def wrap(rows):
    row = rows[0]
    return {**{k:row[k] for k in ("source_class","scope","group_id","repeat","seed")}, "status":"COMPLETE",
            "condition": "cpu-lean-pair" if row["scope"]=="DUAL_DISTINCT_GPU" else f"{row['plan_name']}-solo",
            "workers":rows,"parent_control":row["control"]["parent"],"barrier_release":{"monotonic_ns":3500000000},
            "overlap":shared_overlap(rows),"parent_job_commit_peak_bytes":row["ram"]["job_commit_peak_bytes"]}


def test_matrix_builds_only_the_fixed_solo_or_distinct_device_groups():
    config, _ = source_config()
    a,b = device(0),device(1)
    assert group_plan(config, [])==[]
    singles = group_plan(config,[a])
    assert len(singles)==6 and all(len(x["workers"])==1 for x in singles)
    assert [x["condition"] for x in singles[2:4]]==["cpu-lean-solo","normal-solo"]
    assert len(group_plan(config,[a,device(1,bus=a["pci_bus_id"])]))==6
    assert len(group_plan(config,[a,device(1,sku="different")]))==6
    plan = group_plan(config,[a,b])
    assert len(plan)==9
    pairs = [x for x in plan if x["scope"]=="DUAL_DISTINCT_GPU"]
    assert len(pairs)==3 and all([w["device"]["uuid"] for w in x["workers"]]==[a["uuid"],b["uuid"]] for x in pairs)


def test_control_probe_or_incomplete_trace_cannot_be_imported_as_gpu_training():
    config, source = source_config()
    row = fake_worker(config, source)
    good = wrap([row])
    assert validate_group(good, config, **source)
    with pytest.raises(ValueError, match="completed GPU"):
        validate_group({**good,"source_class":"CPU_CONTROL_FUNCTIONAL_TEST"},config,**source)
    with pytest.raises(ValidationError):
        validate_group({**good,"workers":[{**row,"source_class":"CPU_CONTROL_FUNCTIONAL_TEST"}]},config,**source)
    with pytest.raises(ValueError, match="optimizer"):
        validate_group(wrap([{**row,"steps":row["steps"][:-1]}]),config,**source)


def test_gpu_pair_requires_distinct_physical_devices_and_overlapping_work():
    config, source = source_config()
    a = {**fake_worker(config,source,"cpu-lean",device(0)),"scope":"DUAL_DISTINCT_GPU"}
    b = {**fake_worker(config,source,"cpu-lean",device(1)),"scope":"DUAL_DISTINCT_GPU","worker_id":"w1"}
    pair = wrap([a,b])
    assert pair["overlap"]["overlap_s"]==8
    assert len(validate_group(pair,config,**source))==2
    same = {**b,"device":a["device"]}
    with pytest.raises(ValueError,match="comparable physical GPUs"):
        validate_group(wrap([a,same]),config,**source)
    late = deepcopy(b)
    for phase in late["phases"].values():
        phase["monotonic_ns"] += 15*10**9
    assert shared_overlap([a,late])["overlap_s"]==0
    with pytest.raises(ValueError,match="did not overlap"):
        validate_group(wrap([a,late]),config,**source)


def test_solo_import_preserves_both_cpu_plans_and_strict_gate(tmp_path):
    config, source = source_config()
    both=[fake_worker(config,source,plan) for plan in ("normal","cpu-lean")]
    for row in both:
        write_json(tmp_path/f"{row['plan_name']}.json",wrap([row]))
    observed=import_directory(tmp_path,config,source)
    assert len({p["binding"]["plan_id"] for p in observed["profiles"]})==2
    assert len({p["binding"]["gpu_configuration_id"] for p in observed["profiles"]})==1
    assert observed["alpha_solo_median"]==1 and observed["alpha_pair"] is None
    assert observed["semantic_checks"][0]["same_samples_and_initial_weights"]
    demo=demonstration(observed)
    assert all(c["status"]=="UNKNOWN" for c in demo["certified_deployment_dry_check"].values())
    assert len(demo["simulation_plan_mapping"])==2
    assert demo["cohort"]["completed"]==2 and demo["jobs"][1]["start"]==demo["jobs"][0]["finished"]
    both[1]["semantics"]["first_global_batch_sha256"]="c"*64
    write_json(tmp_path/"cpu-lean.json",wrap([both[1]]))
    with pytest.raises(ValueError,match="training semantics"):
        import_directory(tmp_path,config,source)


def test_historical_recomputation_preserves_pairs_and_native_units():
    review=summarize()
    assert len(review["pairs"])==5
    assert 0.24<review["medians"]["normal"]["step_mean_s"]<0.25
    assert 1 < review["median_paired_wall_ratio"] < 1.08
