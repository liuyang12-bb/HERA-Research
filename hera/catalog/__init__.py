"""Exact source identities, scoped static plans, and compatible Pareto frontiers."""

from collections import defaultdict
from dataclasses import dataclass, field

from hera.models import (
    AllocationCandidate, BandwidthRequirement, CPURequirement, ExecutionPlan, HostMemoryRequirement, LinkKind, OffloadTarget,
    ParentCPURequirement, PerformancePrediction, RequirementBinding, ResourceEvidence, ResourceRequirements, ResourceScope, ScopeKind,
    Unit, VRAMRequirement, EvidenceStatus,
)
from hera.models.workload import identity


@dataclass(frozen=True, slots=True)
class PlanFingerprint:
    workload_id: str
    plan_id: str
    gpu_configuration_id: str
    source_system: str
    source_revision: str

    @classmethod
    def from_plan(cls, plan):
        return cls(plan.workload.key,plan.plan_id,plan.gpu.configuration_id,plan.source.system,plan.source.revision)


@dataclass(frozen=True, slots=True)
class RankEnvelope:
    role: str
    cpu: ResourceEvidence
    ram: ResourceEvidence
    vram: ResourceEvidence
    pcie_per_rank: ResourceEvidence | None = None
    local_numa: bool = False


def certified(value,unit,source):
    return ResourceEvidence(unit,EvidenceStatus.EXACT,source,value=value,certified_lower=value,certified_upper=value)


@dataclass(frozen=True, slots=True)
class CandidateTemplate:
    plan: ExecutionPlan
    ranks: tuple[RankEnvelope, ...]
    iteration: ResourceEvidence
    network: ResourceEvidence | None = None
    allowed_placements: frozenset[str] | None = None
    parent_cpu_budget: ResourceEvidence | None = None
    fingerprint: str = field(init=False)

    def __post_init__(self):
        roles=tuple(sorted(self.ranks,key=lambda rank:rank.role))
        if tuple(role.role for role in roles)!=tuple(group.role for group in self.plan.gpu.groups):
            raise ValueError("Exactly one rank envelope is required per plan role")
        if len(self.plan.gpu.skus)!=1 or self.iteration.unit!=Unit.SECONDS_PER_STEP:
            raise ValueError("The current H2.1 gate accepts one SKU per job and time in seconds per step")
        if self.seconds is not None and self.seconds<=0:
            raise ValueError('Step time must be positive')
        if self.allowed_placements is None and self.plan.source.system not in (
                "SYNTHETIC_FIXTURE","H2_8_EXPLICIT_PROFILE_SIMULATION"):
            raise ValueError("Physical measurements need explicit placement applicability")
        object.__setattr__(self,"ranks",roles)
        evidence=lambda d: None if d is None else (d.unit,d.status,d.value,d.certified_lower,d.certified_upper,
                                                  d.source.system,d.source.revision,d.source.locator,d.source.query_key)
        key=identity("h28-candidate-template",1,self.plan.plan_id,
                     [(r.role,r.local_numa,*(evidence(d) for d in (r.cpu,r.ram,r.vram,r.pcie_per_rank))) for r in roles],
                     evidence(self.iteration),evidence(self.network),
                     sorted(self.allowed_placements) if self.allowed_placements is not None else None,
                     *((evidence(self.parent_cpu_budget),) if self.parent_cpu_budget is not None else ()))
        object.__setattr__(self,"fingerprint",key)

    @property
    def seconds(self):
        return self.iteration.value if self.iteration.status in (
            EvidenceStatus.EXACT,EvidenceStatus.MEASURED,EvidenceStatus.ESTIMATED) else None

    def _domain(self):
        return (self.plan.workload.key,self.plan.batch.global_samples,
                tuple((g.role,g.sku,g.count) for g in self.plan.gpu.groups),self.plan.gpu.topology_class,
                tuple((r.role,r.local_numa,r.pcie_per_rank is not None) for r in self.ranks),
                self.plan.required_link_kinds,self.plan.offload_target,self.network is not None,
                self.allowed_placements,self.parent_cpu_budget is not None)

    def vector(self):
        vector=[self.iteration.certified_upper if self.seconds is not None else None]
        for role in self.ranks:
            vector.extend((role.cpu.demand(Unit.MILLICORES),role.ram.demand(Unit.RAM_BYTES),role.vram.demand(Unit.VRAM_BYTES)))
            if role.pcie_per_rank is not None:
                vector.append(role.pcie_per_rank.demand(Unit.BYTES_PER_SECOND))
        if self.network is not None:
            vector.append(self.network.demand(Unit.BYTES_PER_SECOND))
        if self.parent_cpu_budget is not None:
            vector.append(self.parent_cpu_budget.demand(Unit.PARENT_CPU_BUDGET_BASIS_POINTS))
        return tuple(vector)

    def bind(self, job, placement, state):
        if job.workload.key!=self.plan.workload.key:
            raise ValueError("Job workload is different from its plan evidence")
        if self.allowed_placements is not None and placement.placement_id not in self.allowed_placements:
            return None
        cpu,ram,vram=[],[],[]
        role_index={rank.role:rank for rank in self.ranks}
        pcie=defaultdict(list)
        missing_pcie=False
        nodes,devices,links=state.resource_maps
        for node in placement.nodes:
            envelope=role_index[node.role]
            for rank in node.ranks:
                scope=ResourceScope(ScopeKind.RANK,rank.rank)
                cpu.append(CPURequirement(f"cpu/{rank.rank}",scope,envelope.cpu))
                ram.append(HostMemoryRequirement(f"ram/{rank.rank}",scope,envelope.ram))
                vram.append(VRAMRequirement(f"vram/{rank.rank}",rank.gpu_id,envelope.vram))
                if envelope.pcie_per_rank is not None:
                    group=devices[rank.gpu_id][1].pcie_link_id
                    if group is not None:
                        pcie[group].append(envelope.pcie_per_rank)
                    else:
                        missing_pcie=True
        bandwidth=[]
        for link,rates in pcie.items():
            values=[rate.demand(Unit.BYTES_PER_SECOND) for rate in rates]
            evidence=(ResourceEvidence.unknown(Unit.BYTES_PER_SECOND,self.plan.source,"Uncertified PCIe rate")
                      if None in values else certified(sum(values),Unit.BYTES_PER_SECOND,self.plan.source))
            bandwidth.append(BandwidthRequirement(f"pcie/{link}",link,LinkKind.PCIE,evidence))
        if self.network is not None:
            for link in placement.link_ids:
                if link in links and links[link].kind==LinkKind.NETWORK:
                    bandwidth.append(BandwidthRequirement(f"net/{link}",link,LinkKind.NETWORK,self.network))
        parent = None
        if self.parent_cpu_budget is not None:
            node = nodes.get(placement.coordinator_node_id)
            pool = node.parent_cpu_budget if node else None
            parent = ParentCPURequirement(placement.coordinator_node_id, pool.domain_id if pool else None,
                                          self.parent_cpu_budget)
        req=ResourceRequirements(RequirementBinding(self.plan.plan_id,placement.placement_id,self.fingerprint,self.plan.source),
                                 tuple(cpu),tuple(ram),tuple(vram),None if missing_pcie else tuple(bandwidth),
                                 parent_cpu_budget=parent)
        allocation=AllocationCandidate(job,self.plan,placement,req)
        return CandidateInstance(self,allocation,state.generation)


@dataclass(frozen=True, slots=True)
class CandidateInstance:
    template: CandidateTemplate
    allocation: AllocationCandidate
    generation: int

    @property
    def iteration_seconds(self):
        return self.template.seconds

    def prediction(self):
        source=self.template.plan.source
        speed=self.iteration_seconds
        throughput=(ResourceEvidence.unknown(Unit.SAMPLES_PER_SECOND,source,"No applicable step time")
                    if speed is None else certified(self.template.plan.batch.global_samples/speed,Unit.SAMPLES_PER_SECOND,source))
        return PerformancePrediction("h28-scoped-profile",self.template.iteration,throughput,
                                     self.template.plan.plan_id,self.allocation.placement.placement_id)


class ProfileIndex:
    def __init__(self, templates):
        self._plans=defaultdict(list)
        for template in templates:
            self._plans[PlanFingerprint.from_plan(template.plan)].append(template)

    def lookup(self, plan):
        return tuple(self._plans.get(PlanFingerprint.from_plan(plan),()))


class PlanParetoFrontier:
    @staticmethod
    def prune(templates):
        domains=defaultdict(list)
        for template in templates:
            domains[template._domain()].append((template,template.vector()))
        for group in domains.values():
            eligible=[vector for _,vector in group if None not in vector]
            for template,values in group:
                dominated=(None not in values and any(
                    all(a<=b for a,b in zip(vector,values,strict=True)) and vector!=values for vector in eligible))
                if not dominated:
                    yield template


class CandidateCatalog:
    def __init__(self, templates):
        input_templates=tuple(templates)
        distinct={p.fingerprint:p for p in input_templates}
        self.profiles=ProfileIndex(distinct.values())
        self.full=self._group(distinct.values())
        self.frontier=self._group(PlanParetoFrontier.prune(distinct.values()))
        self.counts={"submitted":len(input_templates),"distinct":len(distinct),
                     "frontier":sum(map(len,self.frontier.values()))}

    @staticmethod
    def _group(templates):
        grouped=defaultdict(list)
        for template in templates:
            grouped[template.plan.workload.key].append(template)
        return {workload:tuple(sorted(plans,key=lambda p:(p.seconds is None,p.seconds or float("inf"),p.fingerprint)))
                for workload,plans in grouped.items()}

    def for_job(self, job, *, pareto=True):
        return (self.frontier if pareto else self.full).get(job.workload.key,())
