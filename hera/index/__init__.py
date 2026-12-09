"""Incremental bitmap intersections for resource and topology prefilters."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

from hera.models import LinkKind, Unit
from hera.resources import ResourceKey, ResourceKind


def bits(mask):
    while mask:
        low=mask & -mask
        yield low.bit_length()-1
        mask^=low


class CapacityIndex:
    """An exact threshold index over equal residuals. UNKNOWN has its own bucket."""

    def __init__(self):
        self.values={}
        self.masks=defaultdict(int)

    def set(self,index,value):
        bit=1<<index
        if index in self.values:
            prior=self.values[index]
            if prior==value:
                return
            self.masks[prior]&=~bit
            if not self.masks[prior]:
                del self.masks[prior]
        self.values[index]=value
        self.masks[value]|=bit

    def above(self,required):
        if required is None:
            return 0, sum(self.masks.values())
        passed=sum(mask for value,mask in self.masks.items() if value is not None and value>=required)
        return passed,self.masks.get(None,0)

    def shortlist(self,mask,limit,*,reverse=False):
        selected=[]
        for key in sorted(self.masks,key=lambda value:(value is None,0 if value is None else -value if reverse else value)):
            selected.extend(islice(bits(self.masks[key]&mask),limit-len(selected)))
            if len(selected)>=limit:
                break
        return selected


@dataclass(frozen=True, slots=True)
class NodeQuery:
    all_nodes: int
    infeasible_mask: int
    possible_mask: int
    unknown_mask: int
    ranked: tuple[str, ...]
    filtered_count: int
    truncated: bool
    dropped_sample: tuple[tuple, ...]


class NodeResourceIndex:
    """Indexes numeric dimensions, NUMA/PCIe domains, and shared network membership."""

    def __init__(self,state,templates):
        self.state=state
        self.nodes=tuple(sorted(state.resource_maps[0]))
        self.positions={name:i for i,name in enumerate(self.nodes)}
        self.all_mask=(1<<len(self.nodes))-1
        self.max_inventory_gpu=max((len(node.gpus) for node in state.nodes),default=0)
        self.sku_mask=defaultdict(int)
        self.numa={}
        self.pcie={}
        self.network_by_node=defaultdict(set)
        self.network_masks={}
        self.topology_unknown=defaultdict(int)
        self.cpu,self.ram,self.slots=CapacityIndex(),CapacityIndex(),CapacityIndex()
        self.parent_cpu = CapacityIndex() if any(node.parent_cpu_budget for node in state.nodes) else None
        self.parent_cpu_nodes = sum(1 << self.positions[node.node_id]
                                    for node in state.nodes if node.parent_cpu_budget)
        self.gpu_known={}
        self.gpu_possible={}
        self.free_cards={}
        self.generation=state.generation
        for template in templates:
            for group,role in zip(template.plan.gpu.groups,template.ranks,strict=True):
                vram=role.vram.demand(Unit.VRAM_BYTES)
                self.gpu_known.setdefault((group.sku,vram),CapacityIndex())
                self.gpu_possible.setdefault((group.sku,vram),CapacityIndex())
        for link in state.links:
            if link.kind==LinkKind.NETWORK:
                self.network_masks[link.link_id]=sum(1<<self.positions[n] for n in set(link.node_ids))
                for name in link.node_ids:
                    self.network_by_node[name].add(link.link_id)
        for node in state.nodes:
            mask=1<<self.positions[node.node_id]
            for gpu in node.gpus:
                self.sku_mask[gpu.sku]|=mask
            self.refresh_node(node.node_id)

    def refresh_node(self,name):
        node=self.state.resource_maps[0][name]
        index=self.positions[name]
        self.cpu.set(index,self.state.free(ResourceKey(ResourceKind.CPU,name)))
        self.ram.set(index,self.state.free(ResourceKey(ResourceKind.HOST_RAM,name)))
        if self.parent_cpu is not None:
            pool = node.parent_cpu_budget
            self.parent_cpu.set(index, self.state.free(ResourceKey(ResourceKind.PARENT_CPU_BUDGET, name, pool.domain_id))
                                if pool else None)
        cards=tuple(g for g in node.gpus if self.state.gpu_owner(g.gpu_id) is None)
        self.free_cards[name]=cards
        self.slots.set(index,len(cards))
        self.numa[name]=None if node.numa_domains is None else {
            d.numa_id:(self.state.free(ResourceKey(ResourceKind.CPU,name,d.numa_id)),
                       self.state.free(ResourceKey(ResourceKind.HOST_RAM,name,d.numa_id))) for d in node.numa_domains
        }
        self.pcie[name]={g.pcie_link_id for g in cards if g.pcie_link_id is not None}
        flags={"numa":node.numa_domains is None or any(g.numa_id is None for g in cards),
               "pcie":any(g.pcie_link_id is None for g in cards),
               "network":not self.network_by_node[name]}
        for key,unknown in flags.items():
            if unknown:
                self.topology_unknown[key]|=1<<index
            else:
                self.topology_unknown[key]&=~(1<<index)
        for (sku,vram),known in self.gpu_known.items():
            eligible=[g for g in cards if g.sku in (sku,None) and
                      (vram is None or (limit:=g.vram_capacity.supply(Unit.VRAM_BYTES)) is None or limit>=vram)]
            exact=sum(g.sku==sku and vram is not None and g.vram_capacity.supply(Unit.VRAM_BYTES) is not None for g in eligible)
            known.set(index,exact)
            self.gpu_possible[sku,vram].set(index,len(eligible))

    def sync(self):
        if self.generation==self.state.generation:
            return
        for node in {key.node_id for key in self.state.changed_since(self.generation) if key.node_id is not None}:
            self.refresh_node(node)
        self.generation=self.state.generation

    def reachable(self,left,right,required=None):
        links=self.network_by_node[left] & self.network_by_node[right]
        return any((free:=self.state.free(ResourceKey(ResourceKind.BANDWIDTH,domain_id=link))) is not None
                   and (required is None or free>=required) for link in links)

    def query_candidate_nodes(self, template, state, *, role_index=0, limit=None, strategy="combined", indexed=True,
                              retry_offset=0):
        if state is not self.state:
            raise ValueError("Resource index belongs to a different topology/ledger context")
        self.sync()
        group=template.plan.gpu.groups[role_index]
        role=template.ranks[role_index]
        vram=role.vram.demand(Unit.VRAM_BYTES)
        cpu=role.cpu.demand(Unit.MILLICORES)
        ram=role.ram.demand(Unit.RAM_BYTES)
        cpu=None if cpu is None else cpu*group.count
        ram=None if ram is None else ram*group.count
        if indexed:
            gk=self.gpu_known[group.sku,vram].above(group.count)[0]
            gp=self.gpu_possible[group.sku,vram].above(group.count)[0]
            ck,cu=self.cpu.above(cpu)
            rk,ru=self.ram.above(ram)
            considered=gp & (ck|cu) & (rk|ru)
            known=gk & ck & rk
        else:
            considered=known=0
            for i,name in enumerate(self.nodes):
                values=(self.cpu.values[i],self.ram.values[i])
                if any(h is not None and have is not None and h>have for h,have in zip((cpu,ram),values)):
                    continue
                if self.gpu_possible[group.sku,vram].values[i]<group.count:
                    continue
                considered|=1<<i
                if None not in (*values,cpu,ram) and self.gpu_known[group.sku,vram].values[i]>=group.count:
                    known|=1<<i
        if template.parent_cpu_budget is not None:
            if self.parent_cpu is None:
                known = 0
            else:
                parent = template.parent_cpu_budget.demand(Unit.PARENT_CPU_BUDGET_BASIS_POINTS)
                ok, uncertain = self.parent_cpu.above(parent)
                considered &= ok | uncertain
                known &= ok
        else:
            known &= ~self.parent_cpu_nodes
        if role.local_numa:
            known&=~self.topology_unknown["numa"]
        if role.pcie_per_rank is not None:
            known&=~self.topology_unknown["pcie"]
        if len(template.ranks)>1:
            known&=~self.topology_unknown["network"]
        unknown=considered & ~known
        count=considered.bit_count()
        if limit is None or count<=limit or not indexed:
            seen=list(bits(considered))
        elif retry_offset:
            pivot=(retry_offset*limit) % len(self.nodes)
            below=(1<<pivot)-1
            prefix=list(islice(bits(considered & ~below),limit))
            seen=prefix+list(islice(bits(considered & below),limit-len(prefix)))
        else:
            # Take bounded shortlists from independent dimensions before evaluating a combined score.
            preferred=known or considered
            seen=set(self.cpu.shortlist(preferred,limit))
            seen.update(self.ram.shortlist(preferred,limit))
            seen.update(self.slots.shortlist(preferred,limit,reverse=True))
            if len(seen)<limit:
                seen.update(islice(bits(unknown),limit))
        metric=self._key(strategy,cpu,ram,unknown)
        ranked=sorted(seen,key=metric)[:limit]
        kept=sum(1<<i for i in ranked)
        omitted=considered & ~kept
        demonstration=tuple((self.nodes[i],self.cpu.values[i],self.ram.values[i],self.slots.values[i])
                            for i in islice(bits(omitted),4))
        return NodeQuery(len(self.nodes),self.all_mask & ~considered,known,unknown,
                         tuple(self.nodes[i] for i in ranked),count,count>len(ranked),demonstration)

    def _key(self,strategy,cpu,ram,unknown):
        if strategy not in ("best_fit","pressure","combined"):
            raise ValueError(f"Unknown node rank strategy {strategy}")

        def order(index):
            name=self.nodes[index]
            free_cpu=self.cpu.values[index]
            free_ram=self.ram.values[index]
            used=0.
            fit=float("inf")
            if None not in (cpu,ram,free_cpu,free_ram):
                cc=max(1,self.state.capacity_limits()[ResourceKey(ResourceKind.CPU,name)])
                rc=max(1,self.state.capacity_limits()[ResourceKey(ResourceKind.HOST_RAM,name)])
                fit=(free_cpu-cpu)/cc+(free_ram-ram)/rc
                used=((free_cpu-cpu)/cc)**2+((free_ram-ram)/rc)**2
            score=(fit if strategy=="best_fit" else -self.slots.values[index] if strategy=="pressure" else fit+used)
            return bool(unknown & (1<<index)),score,name
        return order
