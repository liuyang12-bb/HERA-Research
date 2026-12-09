"""Project the common profile to the unchanged H2.8 event replay."""
from collections import defaultdict
from dataclasses import asdict, replace
import json

from adapters.base import SchedulerAdapter
from benchmark.fixture import GIB, ROOT


class HeraAdapter(SchedulerAdapter):
    system = "hera"
    modes = ("common",)

    def _run(self):
        from experiments.hera.h2_8.fixture import probes
        from hera.catalog import CandidateCatalog, CandidateTemplate, RankEnvelope, certified
        from hera.models import (BatchSemantics, EvidenceSource, ExecutionPlan, GPUConfiguration,
                                 GPUGroup, Job, Parallelism, Unit, WorkloadFingerprint)
        from hera.models.workload import identity
        from hera.resources import GPUDevice, NodeResources, ResourceSnapshot
        from hera.scheduler.incremental_fragmentation import DemandIndex
        from hera.scheduler.scalable import ScalableScheduler, Submission, replay
        from hera.search.budget import SearchConfig

        sku, _, cards = self.cluster.homogeneous_shape("hera")
        entries = list(self.projected())
        source = EvidenceSource("SYNTHETIC_FIXTURE", "h29-v1", "benchmark/small.json")
        vram = self.config["cluster"]["vram_gib_per_gpu"] * GIB
        nodes = []
        for node in self.cluster.nodes:
            name = node.node_id.require("hera", "id")
            inventory = tuple(GPUDevice(f"{name}/g{i}", sku, certified(vram, Unit.VRAM_BYTES, source),
                                        None, None) for i in range(cards))
            nodes.append(NodeResources(name, inventory,
                                       certified(node.cpu_capacity.require("hera", "millicores"), Unit.MILLICORES, source),
                                       certified(node.host_ram.require("hera", "bytes"), Unit.RAM_BYTES, source), (), source))
        snapshot = ResourceSnapshot(0, "h29-small-v1", tuple(nodes), ())
        templates = {}
        arrivals = []
        for key, at, p in entries:
            fingerprint = p.fingerprint.require("hera", "id")
            batch = p.batch_semantics.require("hera", "samples/step")
            gpu_count = p.gpu_requirement.require("hera", "gpu")
            cpu = p.cpu_requirement.require("hera", "millicores")
            ram = p.host_ram_requirement.require("hera", "bytes")
            seconds = 1 / p.performance_evidence.require("hera", "optimizer step/s")
            strategy = p.execution_plan.require("hera", "plan id")
            if gpu_count != 1:
                raise ValueError("This HERA common profile models one GPU per job")
            if fingerprint not in templates:
                work = WorkloadFingerprint(fingerprint, identity("synthetic-model", 1, fingerprint),
                                           "fixed-common-step", "profile-abstract", "fixed-common-optimizer",
                                           "h29-common-v1", source)
                gpu = GPUConfiguration((GPUGroup("rank", sku, 1),), "one-node-one-gpu")
                plan = ExecutionPlan(work, gpu, BatchSemantics(batch, batch, 1), Parallelism(1, 1, 1),
                                     "synthetic-profile", "v1", identity("partition", 1, strategy),
                                     identity("runtime", 1, strategy, cpu, ram), strategy, source)
                envelope = RankEnvelope("rank", certified(cpu, Unit.MILLICORES, source),
                                        certified(ram, Unit.RAM_BYTES, source),
                                        certified(self.config["projections"]["common"]["vram_gib"] * GIB,
                                                  Unit.VRAM_BYTES, source))
                templates[fingerprint] = CandidateTemplate(
                    plan, (envelope,), certified(seconds, Unit.SECONDS_PER_STEP, source))
            template = templates[fingerprint]
            if (template.plan.batch.global_samples, template.ranks[0].cpu.value,
                    template.ranks[0].ram.value, template.seconds, template.plan.strategy) != (
                    batch, cpu, ram, seconds, strategy):
                raise ValueError("A workload fingerprint changed identity or resource/performance input")
            arrivals.append(Submission(at, Job(key, template.plan.workload, p.remaining_steps.require(
                "hera", "optimizer step"), source)))
        catalog = CandidateCatalog(tuple(templates.values()))
        settings_path = ROOT / "experiments" / "hera" / "h2_8" / "search_config.json"
        settings = SearchConfig(**json.loads(settings_path.read_text(encoding="utf-8")))
        settings = replace(settings, per_job_search_budget_ms=None, scheduling_round_budget_ms=None)
        model_types = tuple(template.plan.workload for template in templates.values())
        pool = probes(snapshot, catalog, settings, limit_per_plan=8, job_types=model_types)
        opportunity = defaultdict(list)

        class ObservedDemands(DemandIndex):
            def marginal_loss(self, instance, claims, max_alternatives):
                loss, probes_checked = super().marginal_loss(instance, claims, max_alternatives)
                allocation = instance.allocation
                opportunity[allocation.job.job_id].append({
                    "snapshot_generation": self.generation,
                    "plan_id": instance.template.plan.plan_id,
                    "placement_id": allocation.placement.placement_id,
                    "additional_blocked_demand_share": loss,
                    "weighted_fragmentation_cost": settings.fragmentation_cost * (1.0 if loss is None else loss),
                    "probe_alternatives_checked": probes_checked})
                return loss, probes_checked

        scheduler = ScalableScheduler(snapshot, catalog, pool, settings, demand_factory=ObservedDemands)
        summary, rounds, records = replay(scheduler, arrivals, horizon_seconds=self.config["max_sim_seconds"],
                                          retry_seconds=60, max_idle_retries=3)
        jobs = [{"job_id": row["job"], "arrival_s": row["arrival"], "start_s": row["start"],
                 "completion_s": row["finished"], "plan_id": row["plan"],
                 "placement_id": row["placement"], "nodes_and_gpus": row["nodes_and_gpus"],
                 "native_work": self.jobs[row["job"]].project("hera", "common").remaining_steps.value,
                 "native_work_unit": "optimizer step"} for row in records]
        for row in jobs:
            if row["plan_id"] is None:
                continue
            projected = self.jobs[row["job_id"]].project("hera", "common")
            row["reservations"] = {
                "cpu_millicores": projected.cpu_requirement.value,
                "host_ram_bytes": projected.host_ram_requirement.value,
                "gpu_slots": projected.gpu_requirement.value,
                "vram_bytes": self.config["projections"]["common"]["vram_gib"] * GIB,
            }
        post = scheduler.ledger.snapshot()
        final = {lease.owner_id: {"plan_id": lease.plan_id, "placement_id": lease.placement_id}
                 for lease in post.allocations if lease.state.active}
        allocations = []
        for row in rounds:
            alloc = {decision["job"]: {"plan_id": decision["chosen_plan"],
                                       "placement_id": decision["chosen_placement"]}
                     for decision in row["decisions"] if decision["chosen_plan"] is not None}
            allocations.append({**row, "at_s": row["at"], "new_reservations": alloc})
        reservations = summary["reservation"]
        return self.result_from(
            {"policy": "H2.8 ScalableScheduler", "profile": "benchmark/small.json::projections.common",
             "search_settings": asdict(settings), "profile_ids": {k: v.plan.plan_id for k, v in templates.items()},
             "demand_probe_fingerprints": sorted(templates), "termination": summary["termination"],
             "native_opportunity_cost": dict(opportunity), "active_leases_at_end": len(final),
             "nonzero_resource_claims_at_end": len(post.usage())},
            jobs, allocations, final, (reservations["GPU_SLOT"], "H2.8 ledger GPU slot-seconds / capacity-seconds"),
            "H2.8 ScalableScheduler.schedule including demand observation",
            cpu=(reservations["CPU"], "H2.8 reserved millicore-seconds / capacity-seconds"),
            ram=(reservations["HOST_RAM"], "H2.8 reserved host-byte-seconds / capacity-seconds"))
