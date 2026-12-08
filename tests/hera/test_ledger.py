"""Synthetic, in-memory capacity fixtures for transaction correctness only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
import unittest
from unittest.mock import patch

from hera.ledger import AdmissionRejected, GenerationConflict, LeaseStateError, NodeResourceLedger
from hera.models import (
    AllocationCandidate, BandwidthRequirement, BatchSemantics, CPURequirement,
    EvidenceSource, EvidenceStatus, ExecutionPlan, GPUConfiguration, GPUGroup,
    HostMemoryRequirement, Job, LinkKind, NodePlacement, OffloadTarget, Parallelism,
    PlacedNode, RankPlacement, RequirementBinding, ResourceEvidence, ResourceRequirements,
    ResourceScope, ScopeKind, Unit, VRAMRequirement, WorkloadFingerprint,
)
from hera.resources import (
    BandwidthDomain, FeasibilityStatus, GPUDevice, LeaseState, NUMADomain,
    NodeResources, ResourceKey, ResourceKind, ResourceSnapshot, check_candidate_feasibility,
)


SOURCE = EvidenceSource("unit-test-fixture", "1", "synthetic inventory; no training measurements")


def digest(char):
    return "sha256:" + char * 64


def certified(unit, value):
    return ResourceEvidence(unit, EvidenceStatus.EXACT, SOURCE, value, value, value)


def make_snapshot(*, cpu=4000, ram=8000, bandwidth=100, managed_numa=False):
    nodes = []
    for node_id in ("a", "b"):
        domains = ()
        if managed_numa:
            domains = (
                NUMADomain("0", certified(Unit.MILLICORES, 2000), certified(Unit.RAM_BYTES, 4000)),
                NUMADomain("1", certified(Unit.MILLICORES, 2000), certified(Unit.RAM_BYTES, 4000)),
            )
        nodes.append(NodeResources(
            node_id,
            tuple(GPUDevice(f"{node_id}{i}", "A40", certified(Unit.VRAM_BYTES, 16000),
                            str(i), f"pcie-{node_id}") for i in range(2)),
            certified(Unit.MILLICORES, cpu), certified(Unit.RAM_BYTES, ram), domains, SOURCE,
        ))
    links = (BandwidthDomain("pcie-a", LinkKind.PCIE, certified(Unit.BYTES_PER_SECOND, bandwidth), ("a",)),
             BandwidthDomain("pcie-b", LinkKind.PCIE, certified(Unit.BYTES_PER_SECOND, bandwidth), ("b",)),
             BandwidthDomain("net", LinkKind.NETWORK, certified(Unit.BYTES_PER_SECOND, bandwidth), ("a", "b")))
    return ResourceSnapshot(0, "test-topology", nodes, links)


def make_candidate(
    *, owner="job-a", gpu_sku="A40", nodes=(("a", ("a0",)),), cpu=1000, ram=1000,
    bandwidth=25, numa=None, local_numa=False, offload=OffloadTarget.NONE,
):
    workload = WorkloadFingerprint("test", digest("a"), "input", "fp32", "adam", "1", SOURCE)
    job = Job(owner, workload, 10, SOURCE)
    groups = tuple(GPUGroup(f"role-{node}", gpu_sku, len(gpus)) for node, gpus in nodes)
    gpu_config = GPUConfiguration(groups, "test-fabric")
    plan = ExecutionPlan(
        workload, gpu_config, BatchSemantics(8, 4, 2),
        Parallelism(1, 1, gpu_config.count), "test", "1", digest("b"), digest("c"), "test-plan",
        SOURCE, offload_target=offload,
    )
    placed = []
    rank_index = 0
    for node, gpus in nodes:
        ranks = []
        for gpu_id in gpus:
            ranks.append(RankPlacement(rank_index, gpu_id, numa, local_numa))
            rank_index += 1
        placed.append(PlacedNode(f"role-{node}", node, ranks))
    link_id = "net" if len(nodes) > 1 else f"pcie-{nodes[0][0]}"
    kind = LinkKind.NETWORK if len(nodes) > 1 else LinkKind.PCIE
    placement = NodePlacement(placed, nodes[0][0], (link_id,), "test-topology", SOURCE)
    binding = RequirementBinding(plan.plan_id, placement.placement_id, "test-resource-v1", SOURCE)

    def target(node):
        return ResourceScope(ScopeKind.NODE, node, numa)

    def amount(value, node):
        return value[node] if isinstance(value, dict) else value

    req = ResourceRequirements(
        binding,
        tuple(CPURequirement(f"cpu-{node}", target(node), certified(Unit.MILLICORES, amount(cpu, node)))
              for node, _ in nodes),
        tuple(HostMemoryRequirement(f"ram-{node}", target(node), certified(Unit.RAM_BYTES, amount(ram, node)))
              for node, _ in nodes),
        tuple(VRAMRequirement(f"vram-{gpu}", gpu, certified(Unit.VRAM_BYTES, 4000))
              for _, gpus in nodes for gpu in gpus),
        (BandwidthRequirement("bw", link_id, kind, certified(Unit.BYTES_PER_SECOND, bandwidth)),),
    )
    return AllocationCandidate(job, plan, placement, req)


def with_binding(candidate, *, plan=None, placement=None):
    """Update fixture identities explicitly when intentionally testing a different valid subject."""
    plan = plan or candidate.plan
    placement = placement or candidate.placement
    binding = replace(candidate.requirements.binding, plan_id=plan.plan_id, placement_id=placement.placement_id)
    return replace(candidate, plan=plan, placement=placement,
                   requirements=replace(candidate.requirements, binding=binding))


class FeasibilityTests(unittest.TestCase):
    def check(self, candidate, status, *, snapshot=None, code=None, subject=None):
        outcome = check_candidate_feasibility(candidate, snapshot or make_snapshot())
        self.assertEqual(outcome.status, status)
        if code:
            self.assertTrue(any(item.code == code and (subject is None or subject == item.subject)
                                for item in outcome.checks), outcome.checks)
        return outcome

    def test_gpu_available_but_cpu_insufficient(self):
        self.check(make_candidate(cpu=4001), FeasibilityStatus.FAIL,
                   code="CAPACITY_EXCEEDED", subject="CPU/a")

    def test_gpu_available_but_host_ram_insufficient(self):
        self.check(make_candidate(ram=8001), FeasibilityStatus.FAIL,
                   code="CAPACITY_EXCEEDED", subject="HOST_RAM/a")

    def test_cpu_fits_while_ram_does_not(self):
        result = self.check(make_candidate(cpu=4000, ram=8100), FeasibilityStatus.FAIL)
        by_resource = {row.subject: row for row in result.checks}
        self.assertEqual(by_resource["CPU/a"].status, FeasibilityStatus.PASS)
        self.assertEqual(by_resource["HOST_RAM/a"].status, FeasibilityStatus.FAIL)

    def test_gpu_sku_is_checked_against_physical_device(self):
        self.check(make_candidate(gpu_sku="A100"), FeasibilityStatus.FAIL, code="GPU_SKU_MISMATCH")

    def test_duplicate_device_in_a_placement_is_rejected(self):
        self.check(make_candidate(nodes=(("a", ("a0", "a0")),)), FeasibilityStatus.FAIL,
                   code="DUPLICATE_GPU_ID")

    def test_duplicate_cpu_requirement_id(self):
        c = make_candidate()
        self.check(replace(c, requirements=replace(c.requirements, cpu=c.requirements.cpu * 2)),
                   FeasibilityStatus.FAIL, code="DUPLICATE_OR_EMPTY_REQUIREMENT_ID")

    def test_duplicate_ram_requirement_id(self):
        c = make_candidate()
        self.check(replace(c, requirements=replace(c.requirements, host_memory=c.requirements.host_memory * 2)),
                   FeasibilityStatus.FAIL, code="DUPLICATE_OR_EMPTY_REQUIREMENT_ID")

    def test_bandwidth_exceeds_link_capacity(self):
        self.check(make_candidate(bandwidth=101), FeasibilityStatus.FAIL,
                   code="CAPACITY_EXCEEDED", subject="BANDWIDTH/pcie-a")

    def test_unknown_demand_cannot_become_zero(self):
        c = make_candidate()
        cpu = replace(c.requirements.cpu[0], reserved=ResourceEvidence.unknown(
            Unit.MILLICORES, SOURCE, "no measured envelope"
        ))
        self.check(replace(c, requirements=replace(c.requirements, cpu=(cpu,))),
                   FeasibilityStatus.UNKNOWN, code="DEMAND_UNCERTIFIED")
        ledger = NodeResourceLedger(make_snapshot())
        with self.assertRaises(AdmissionRejected):
            ledger.reserve(replace(c, requirements=replace(c.requirements, cpu=(cpu,))), 0)
        self.assertEqual(ledger.snapshot().usage(), {})

    def test_known_failure_overrides_unknown(self):
        c = make_candidate(ram=9000)
        self.check(replace(c, requirements=replace(c.requirements, bandwidth=None)),
                   FeasibilityStatus.FAIL, code="BANDWIDTH_REQUIREMENTS_UNKNOWN")

    def test_multinode_checks_each_node_not_global_sum(self):
        c = make_candidate(nodes=(("a", ("a0",)), ("b", ("b0",))),
                           cpu={"a": 5000, "b": 1000}, ram={"a": 1000, "b": 2000})
        self.check(c, FeasibilityStatus.FAIL, code="CAPACITY_EXCEEDED", subject="CPU/a")

    def test_numa_shortage_when_node_capacity_fits(self):
        c = make_candidate(cpu=2900, numa="0", local_numa=True)
        self.check(c, FeasibilityStatus.FAIL, snapshot=make_snapshot(managed_numa=True),
                   code="CAPACITY_EXCEEDED", subject="CPU/a/0")

    def test_unknown_numa_pool_rejects_unbound_positive_demand(self):
        self.check(make_candidate(), FeasibilityStatus.UNKNOWN, snapshot=make_snapshot(managed_numa=True),
                   code="NUMA_BINDING_UNKNOWN")

    def test_certified_numa_claim_is_charged_to_both_levels(self):
        snapshot = make_snapshot(managed_numa=True)
        ledger = NodeResourceLedger(snapshot)
        lease = ledger.reserve(make_candidate(numa="0", local_numa=True), 0)
        self.assertEqual(ledger.snapshot().usage()[ResourceKey(ResourceKind.CPU, "a", "0")], 1000)
        self.assertEqual(ledger.snapshot().usage()[ResourceKey(ResourceKind.CPU, "a")], 1000)
        ledger.commit(lease.lease_id)
        ledger.validate()

    def test_workload_plan_binding_is_not_reused_after_strategy_change(self):
        c = make_candidate()
        new_plan = replace(c.plan, activation_checkpointing=True)
        self.assertNotEqual(new_plan.plan_id, c.plan.plan_id)
        self.check(replace(c, plan=new_plan), FeasibilityStatus.FAIL, code="BINDING_MISMATCH")

    def test_physical_binding_prevents_reuse_at_different_gpus(self):
        c = make_candidate()
        target = make_candidate(nodes=(("a", ("a1",)),))
        self.check(replace(target, requirements=c.requirements), FeasibilityStatus.FAIL, code="BINDING_MISMATCH")

    def test_measured_value_is_not_an_upper_bound_by_itself(self):
        c = make_candidate()
        measured = ResourceEvidence(Unit.MILLICORES, EvidenceStatus.MEASURED, SOURCE, value=1000)
        requirement = replace(c.requirements.cpu[0], reserved=measured)
        self.check(replace(c, requirements=replace(c.requirements, cpu=(requirement,))),
                   FeasibilityStatus.UNKNOWN, code="DEMAND_UNCERTIFIED")

    def test_interpolated_data_cannot_certify_hard_demand(self):
        c = make_candidate()
        estimate = ResourceEvidence(Unit.RAM_BYTES, EvidenceStatus.INTERPOLATED, SOURCE, value=2000)
        host = replace(c.requirements.host_memory[0], peak=estimate)
        self.check(replace(c, requirements=replace(c.requirements, host_memory=(host,))),
                   FeasibilityStatus.UNKNOWN, code="DEMAND_UNCERTIFIED")
        with self.assertRaises(ValueError):
            replace(estimate, certified_upper=3000)

    def test_wrong_cpu_unit_does_not_pass_admission(self):
        c = make_candidate()
        req = replace(c.requirements.cpu[0], reserved=certified(Unit.THREADS, 4))
        self.check(replace(c, requirements=replace(c.requirements, cpu=(req,))),
                   FeasibilityStatus.UNKNOWN, code="DEMAND_UNCERTIFIED")

    def test_certified_upper_not_observed_demand_controls_admission(self):
        c = make_candidate()
        demand = ResourceEvidence(Unit.MILLICORES, EvidenceStatus.MEASURED, SOURCE,
                                  value=1000, certified_upper=4500)
        req = replace(c.requirements.cpu[0], reserved=demand)
        result = self.check(replace(c, requirements=replace(c.requirements, cpu=(req,))),
                            FeasibilityStatus.FAIL, code="CAPACITY_EXCEEDED", subject="CPU/a")
        constraint = next(x for x in result.checks if x.subject == "CPU/a")
        self.assertEqual((constraint.requested, constraint.available), (4500, 4000))

    def test_certified_lower_not_observed_capacity_controls_admission(self):
        inventory = make_snapshot()
        capacity = ResourceEvidence(Unit.RAM_BYTES, EvidenceStatus.MEASURED, SOURCE,
                                    value=8000, certified_lower=500)
        node = replace(inventory.nodes[0], ram_capacity=capacity)
        snapshot = replace(inventory, nodes=(node, inventory.nodes[1]))
        self.check(make_candidate(), FeasibilityStatus.FAIL, snapshot=snapshot,
                   code="CAPACITY_EXCEEDED", subject="HOST_RAM/a")

    def test_missing_capacity_certificate_is_unknown(self):
        inventory = make_snapshot()
        node = replace(inventory.nodes[0], ram_capacity=ResourceEvidence.unknown(
            Unit.RAM_BYTES, SOURCE, "inventory omitted capacity"
        ))
        self.check(make_candidate(), FeasibilityStatus.UNKNOWN, code="CAPACITY_UNCERTIFIED",
                   subject="HOST_RAM/a", snapshot=replace(inventory, nodes=(node, inventory.nodes[1])))

    def test_link_required_by_plan_cannot_be_omitted(self):
        c = make_candidate()
        plan = replace(c.plan, required_link_kinds=(LinkKind.NETWORK,))
        self.check(with_binding(c, plan=plan), FeasibilityStatus.UNKNOWN, code="LINK_KIND_REQUIRED")

    def test_offload_link_must_cover_the_gpu_root(self):
        c = make_candidate(offload=OffloadTarget.HOST)
        self.check(c, FeasibilityStatus.PASS)
        inventory = make_snapshot()
        node = inventory.nodes[0]
        detached = replace(node, gpus=(replace(node.gpus[0], pcie_link_id=None), node.gpus[1]))
        self.check(c, FeasibilityStatus.UNKNOWN, code="OFFLOAD_PCIE_UNKNOWN",
                   snapshot=replace(inventory, nodes=(detached, inventory.nodes[1])))

    def test_mixed_gpu_interface_is_not_admissible(self):
        c = make_candidate(nodes=(("a", ("a0",)), ("b", ("b0",))))
        mixed = replace(c.plan.gpu, groups=(GPUGroup("role-a", "A40", 1), GPUGroup("role-b", "A100", 1)))
        self.check(with_binding(c, plan=replace(c.plan, gpu=mixed)), FeasibilityStatus.FAIL,
                   code="MIXED_SKU_UNSUPPORTED")

    def test_rank_gpu_job_and_node_scopes_charge_distinct_nodes(self):
        c = make_candidate(nodes=(("a", ("a0",)), ("b", ("b0",))))
        head = CPURequirement("control", ResourceScope(ScopeKind.JOB, c.job.job_id), certified(Unit.MILLICORES, 250))
        ranks = (
            CPURequirement("rank-a", ResourceScope(ScopeKind.RANK, 0), certified(Unit.MILLICORES, 1000)),
            CPURequirement("gpu-b", ResourceScope(ScopeKind.GPU, "b0"), certified(Unit.MILLICORES, 1250)),
        )
        c = replace(c, requirements=replace(c.requirements, cpu=(head, *ranks)))
        report = self.check(c, FeasibilityStatus.PASS)
        values = {str(claim.key): claim.amount for claim in report.claims}
        self.assertEqual(values["CPU/a"], 1250)
        self.assertEqual(values["CPU/b"], 1250)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = NodeResourceLedger(make_snapshot())

    def tearDown(self):
        self.ledger.validate()

    def reserve(self, candidate=None):
        return self.ledger.reserve(candidate or make_candidate(), self.ledger.snapshot().generation)

    def test_reservation_charges_all_resources_and_sets_owner(self):
        lease = self.reserve()
        snapshot = self.ledger.snapshot()
        self.assertEqual(lease.state, LeaseState.RESERVED)
        self.assertEqual(snapshot.generation, 1)
        self.assertEqual(snapshot.gpu_owner("a0"), "job-a")
        self.assertEqual({str(key): value for key, value in snapshot.usage().items()},
                         {"GPU_SLOT/a/a0": 1, "VRAM/a/a0": 4000, "CPU/a": 1000,
                          "HOST_RAM/a": 1000, "BANDWIDTH/pcie-a": 25})

    def test_second_owner_cannot_double_book_gpu(self):
        self.reserve()
        before = self.ledger.snapshot()
        with self.assertRaises(AdmissionRejected):
            self.reserve(make_candidate(owner="job-b"))
        self.assertEqual(self.ledger.snapshot(), before)

    def test_two_gpus_cannot_double_book_node_cpu(self):
        self.reserve(make_candidate(cpu=2500))
        with self.assertRaises(AdmissionRejected) as ctx:
            self.reserve(make_candidate(owner="job-b", nodes=(("a", ("a1",)),), cpu=2000))
        self.assertTrue(any(x.subject == "CPU/a" and x.status == FeasibilityStatus.FAIL
                            for x in ctx.exception.report.checks))
        self.assertIsNone(self.ledger.snapshot().gpu_owner("a1"))

    def test_two_gpus_cannot_double_book_node_ram(self):
        self.reserve(make_candidate(ram=4800))
        with self.assertRaises(AdmissionRejected) as ctx:
            self.reserve(make_candidate(owner="job-b", nodes=(("a", ("a1",)),), ram=4000))
        self.assertTrue(any(x.subject == "HOST_RAM/a" and x.status == FeasibilityStatus.FAIL
                            for x in ctx.exception.report.checks))

    def test_shared_link_counts_multiple_reservations(self):
        self.reserve(make_candidate(bandwidth=80))
        with self.assertRaises(AdmissionRejected):
            self.reserve(make_candidate(owner="job-b", nodes=(("a", ("a1",)),), bandwidth=21))

    def test_staged_multiresource_failure_rolls_back_everything(self):
        self.reserve()
        before = self.ledger.snapshot()
        original_validate = self.ledger._validate_snapshot

        def fail_after_staging(proposal):
            original_validate(proposal)
            self.assertEqual(proposal.gpu_owner("b0"), "job-b")
            self.assertEqual(proposal.usage()[ResourceKey(ResourceKind.CPU, "b")], 1000)
            self.assertEqual(proposal.usage()[ResourceKey(ResourceKind.HOST_RAM, "b")], 1000)
            self.assertEqual(proposal.usage()[ResourceKey(ResourceKind.BANDWIDTH, domain_id="pcie-b")], 25)
            raise RuntimeError("Injected late failure before publication")

        with patch.object(self.ledger, "_validate_snapshot", side_effect=fail_after_staging):
            with self.assertRaisesRegex(RuntimeError, "Injected late failure"):
                self.reserve(make_candidate(owner="job-b", nodes=(("b", ("b0",)),)))
        self.assertEqual(self.ledger.snapshot(), before)
        self.assertEqual(self.ledger.audit_log()[-1].outcome, "REJECTED")

    def test_explicit_rollback_releases_all_reserved_claims(self):
        lease = self.reserve()
        rolled_back = self.ledger.rollback(lease.lease_id)
        self.assertEqual(rolled_back.state, LeaseState.ROLLED_BACK)
        self.assertEqual(self.ledger.snapshot().usage(), {})
        self.assertEqual(self.ledger.rollback(lease.lease_id), rolled_back)

    def test_commit_is_idempotent(self):
        lease = self.reserve()
        value = self.ledger.commit(lease.lease_id)
        before = self.ledger.snapshot()
        self.assertEqual(value.state, LeaseState.COMMITTED)
        self.assertEqual(value, self.ledger.commit(lease.lease_id))
        self.assertEqual(before, self.ledger.snapshot())
        self.assertEqual(self.ledger.audit_log()[-1].outcome, "IDEMPOTENT")

    def test_release_after_commit_restores_capacity(self):
        receipt = self.reserve()
        self.ledger.commit(receipt.lease_id)
        released = self.ledger.release("job-a")
        self.assertEqual(released.state, LeaseState.RELEASED)
        self.assertEqual(self.ledger.snapshot().usage(), {})
        self.assertIsNone(self.ledger.snapshot().gpu_owner("a0"))
        self.assertEqual(self.ledger.snapshot().generation, 3)

    def test_repeated_release_cannot_change_state(self):
        receipt = self.reserve()
        self.ledger.commit(receipt.lease_id)
        self.ledger.release("job-a")
        previous = self.ledger.snapshot()
        with self.assertRaises(LeaseStateError):
            self.ledger.release("job-a")
        self.assertEqual(self.ledger.snapshot(), previous)

    def test_release_requires_the_actual_owner_and_a_commit(self):
        receipt = self.reserve()
        with self.assertRaises(LeaseStateError):
            self.ledger.release("job-a")
        self.ledger.commit(receipt.lease_id)
        with self.assertRaises(LeaseStateError):
            self.ledger.release("other-job")
        self.assertEqual(self.ledger.snapshot().gpu_owner("a0"), "job-a")

    def test_stale_generation_does_not_modify_any_resource(self):
        generation = self.ledger.snapshot().generation
        self.reserve()
        previous = self.ledger.snapshot()
        with self.assertRaises(GenerationConflict):
            self.ledger.reserve(make_candidate(owner="job-b", nodes=(("b", ("b0",)),)), generation)
        self.assertEqual(self.ledger.snapshot(), previous)

    def test_parallel_callers_cannot_both_spend_the_same_generation(self):
        ready = Barrier(2)

        def run(owner):
            candidate = make_candidate(owner=owner)
            ready.wait(timeout=5)
            try:
                self.ledger.reserve(candidate, 0)
            except GenerationConflict:
                return "STALE"
            return "RESERVED"

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(run, ("job-a", "job-b")), ("STALE", "RESERVED"))
        self.assertEqual(self.ledger.snapshot().generation, 1)
        self.assertEqual(len(self.ledger.snapshot().allocations), 1)

    def test_multinode_reservation_is_held_and_released_as_one_group(self):
        c = make_candidate(nodes=(("a", ("a0",)), ("b", ("b0",))), cpu={"a": 900, "b": 800})
        receipt = self.reserve(c)
        self.assertEqual(self.ledger.snapshot().gpu_owner("a0"), "job-a")
        self.assertEqual(self.ledger.snapshot().gpu_owner("b0"), "job-a")
        self.assertEqual(self.ledger.snapshot().usage()[ResourceKey(ResourceKind.CPU, "b")], 800)
        self.ledger.commit(receipt.lease_id)
        self.ledger.release("job-a")
        self.assertEqual(self.ledger.snapshot().usage(), {})

    def test_owner_id_cannot_be_reused_after_release(self):
        receipt = self.reserve()
        self.ledger.commit(receipt.lease_id)
        self.ledger.release("job-a")
        before = self.ledger.snapshot()
        with self.assertRaises(AdmissionRejected) as ctx:
            self.reserve(make_candidate(owner="job-a", nodes=(("b", ("b0",)),)))
        self.assertTrue(any(item.code == "OWNER_ALREADY_RELEASED" for item in ctx.exception.report.checks))
        self.assertEqual(self.ledger.snapshot(), before)

    def test_rollback_allows_a_fresh_attempt_for_same_owner(self):
        first = self.reserve()
        self.ledger.rollback(first.lease_id)
        second = self.reserve()
        self.assertNotEqual(first.lease_id, second.lease_id)
        self.assertEqual(self.ledger.snapshot().gpu_owner("a0"), "job-a")

    def test_terminal_lease_never_reacquires_released_resources(self):
        receipt = self.reserve()
        self.ledger.commit(receipt.lease_id)
        self.ledger.release("job-a")
        with self.assertRaises(LeaseStateError):
            self.ledger.commit(receipt.lease_id)
        self.assertEqual(self.ledger.snapshot().usage(), {})

    def test_audit_preserves_order_reasons_and_unchanged_failed_generation(self):
        lease = self.reserve()
        self.ledger.commit(lease.lease_id)
        with self.assertRaises(AdmissionRejected):
            self.reserve(make_candidate(owner="job-b", nodes=(("b", ("b0",)),), ram=9000))
        self.ledger.release("job-a")
        events = self.ledger.audit_log()
        self.assertEqual([e.sequence for e in events], [1, 2, 3, 4])
        self.assertEqual([e.action for e in events], ["RESERVE", "COMMIT", "RESERVE", "RELEASE"])
        self.assertEqual(events[2].generation_before, events[2].generation_after)
        self.assertTrue(any(c.subject == "HOST_RAM/b" and c.status == FeasibilityStatus.FAIL
                            for c in events[2].checks))


if __name__ == "__main__":
    unittest.main()
