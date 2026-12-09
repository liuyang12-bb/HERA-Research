"""Bounded hierarchical placement with delayed GPU/rank materialization."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import comb, prod
from time import perf_counter_ns

from hera.models import LinkKind, NodePlacement, OffloadTarget, PlacedNode, RankPlacement, Unit
from hera.resources import ResourceKey, ResourceKind
from hera.resources.gpu_equivalence import gpu_shape


@dataclass(frozen=True, slots=True)
class PlacementTemplate:
    assignments: tuple
    links: tuple[str, ...]

    def bind(self, profile, state):
        ranks=[]
        index=0
        domains={r.role:r.local_numa for r in profile.ranks}
        for group,node,devices in sorted(self.assignments,key=lambda item:item[0]):
            mapped=tuple(RankPlacement(index+i,g.gpu_id,g.numa_id,domains[group]) for i,g in enumerate(devices))
            ranks.append(PlacedNode(group,node,mapped))
            index+=len(mapped)
        return NodePlacement(tuple(ranks),ranks[0].node_id,self.links,state.topology_revision,profile.plan.source)


@dataclass(slots=True)
class PlacementAudit:
    all_nodes: int = 0
    possible_nodes: int = 0
    unknown_nodes: int = 0
    selected_nodes: int = 0
    explored_branches: int = 0
    pruned_branches: int = 0
    yielded: int = 0
    upper_bound: int = 0
    filtering_ns: int = 0
    enumeration_ns: int = 0
    truncation: set = field(default_factory=set)
    dropped_shapes: list = field(default_factory=list)


def _groups(cards, count, exact):
    if exact:
        yield from combinations(cards,count)
        return
    buckets=defaultdict(list)
    for card in cards:
        buckets[gpu_shape(card)].append(card)
    choices=list(buckets.values())
    remaining=[0]*(len(choices)+1)
    for i in range(len(choices)-1,-1,-1):
        remaining[i]=remaining[i+1]+len(choices[i])

    def assign(i,n,selected):
        if n==0:
            yield selected
        elif i<len(choices):
            for amount in range(min(n,len(choices[i])),max(0,n-remaining[i+1])-1,-1):
                yield from assign(i+1,n-amount,selected+tuple(choices[i][:amount]))
    yield from assign(0,count,())


def _cards(index,node,group,role):
    needed=role.vram.demand(Unit.VRAM_BYTES)
    return tuple(g for g in index.free_cards[node] if g.sku in (group.sku,None) and (
        needed is None or (supply:=g.vram_capacity.supply(Unit.VRAM_BYTES)) is None or supply>=needed))


def _network(index,node_ids,rate):
    """Find a small shared-domain spanning route. Uncertified routes remain diagnostic."""
    pool=set().union(*(index.network_by_node[n] for n in node_ids))
    links=index.state.resource_maps[2]
    overlap={key:node_ids & set(links[key].node_ids) for key in pool}
    available={key:members for key,members in overlap.items() if len(members)>1 and (
        (free:=index.state.free(ResourceKey(ResourceKind.BANDWIDTH,domain_id=key))) is not None
        and (rate is None or free>=rate))}
    reached={min(node_ids)}
    selected=[]
    while reached!=node_ids:
        touching=[(key,members) for key,members in available.items()
                  if members & reached and members-reached]
        if not touching:
            return (),False
        key,members=min(touching,key=lambda p:(-len(p[1]-reached),p[0]))
        reached.update(members)
        selected.append(key)
    return tuple(selected),True


def placements(profile,index,budget,audit,*,retry_offset=0,exact_gpu_sets=None,node_limit=None):
    cfg=budget.manager.config
    start=perf_counter_ns()
    choices=[]
    bounds=[]
    for ri,(group,envelope) in enumerate(zip(profile.plan.gpu.groups,profile.ranks,strict=True)):
        matter=index.query_candidate_nodes(profile,index.state,role_index=ri,
                                            limit=cfg.max_nodes_per_candidate if node_limit is None else node_limit,strategy=cfg.strategy,
                                            indexed=cfg.indexed_nodes,retry_offset=retry_offset)
        audit.all_nodes+=matter.all_nodes
        audit.possible_nodes+=matter.filtered_count
        audit.unknown_nodes+=matter.unknown_mask.bit_count()
        audit.selected_nodes+=len(matter.ranked)
        audit.dropped_shapes.extend(matter.dropped_sample)
        if matter.truncated:
            audit.truncation.add("TOP_M_NODES")
        theory_max=max((len(index.free_cards[n]) for n in matter.ranked),default=0)
        if matter.truncated:
            theory_max=max(theory_max,index.max_inventory_gpu)
        bounds.append(matter.filtered_count*comb(theory_max,group.count))
        choices.append((group,envelope,matter.ranked))
    audit.filtering_ns+=perf_counter_ns()-start
    audit.upper_bound=prod(bounds)
    choices.sort(key=lambda value:(len(value[2]),-value[0].count,value[0].role))
    exact = (cfg.exact_gpu_sets if exact_gpu_sets is None else exact_gpu_sets) or profile.allowed_placements is not None
    need_pcie=(profile.plan.offload_target==OffloadTarget.HOST or LinkKind.PCIE in profile.plan.required_link_kinds
               or any(role.pcie_per_rank is not None for role in profile.ranks))
    rate=profile.network.demand(Unit.BYTES_PER_SECOND) if profile.network is not None else None

    def visit(depth,selected,used):
        if not budget.available():
            return
        if depth==len(choices):
            link_ids={g.pcie_link_id for _,_,cards in selected for g in cards if need_pcie and g.pcie_link_id}
            if len(used)>1:
                route,verified=_network(index,used,rate)
                link_ids.update(route)
                if not verified:
                    audit.truncation.add("NETWORK_PATH_UNVERIFIED")
            audit.yielded+=1
            yield PlacementTemplate(tuple(selected),tuple(sorted(link_ids)))
            return
        remaining_nodes={node for _,_,nodes in choices[depth:] for node in nodes if node not in used}
        if len(remaining_nodes)<len(choices)-depth:
            audit.pruned_branches+=1
            return
        gpu,envelope,nodes=choices[depth]
        for node in nodes:
            if node in used:
                audit.pruned_branches+=1
                continue
            available=_cards(index,node,gpu,envelope)
            if not exact and len(available)>gpu.count:
                distinct={gpu_shape(g) for g in available}
                if len(distinct)<len(available):
                    audit.truncation.add("GPU_ID_EQUIVALENCE")
            for cards in _groups(available,gpu.count,exact):
                if not budget.available():
                    return
                if cfg.max_branches_per_plan is not None and audit.explored_branches>=cfg.max_branches_per_plan:
                    audit.truncation.add("PLACEMENT_BRANCHES")
                    return
                if cfg.max_placements_per_plan is not None and audit.yielded>=cfg.max_placements_per_plan:
                    audit.truncation.add("TOP_K_PLACEMENTS")
                    return
                audit.explored_branches+=1
                yield from visit(depth+1,(*selected,(gpu.role,node,cards)),used|{node})
                if audit.truncation & {"PLACEMENT_BRANCHES","TOP_K_PLACEMENTS"}:
                    return

    iterator=visit(0,(),frozenset())
    while True:
        before=perf_counter_ns()
        try:
            option=next(iterator)
        except StopIteration:
            audit.enumeration_ns+=perf_counter_ns()-before
            return
        audit.enumeration_ns+=perf_counter_ns()-before
        yield option
