"""Schema v1 for a physical-node inventory and independently sourced resources."""
from dataclasses import dataclass

from benchmark.evidence import Field


@dataclass(frozen=True, slots=True)
class Node:
    node_id: Field
    gpu_sku: Field
    gpu_count: Field
    cpu_capacity: Field
    host_ram: Field
    numa: Field
    pcie: Field
    network: Field


@dataclass(frozen=True, slots=True)
class Cluster:
    nodes: tuple[Node, ...]

    def __post_init__(self):
        ids = [node.node_id.value for node in self.nodes]
        if not ids or len(set(ids)) != len(ids) or None in ids:
            raise ValueError("Cluster requires distinct node IDs")
        if any(type(n.gpu_count.value) is not int or n.gpu_count.value < 1 for n in self.nodes):
            raise ValueError("Node gpu_count must be a positive integer")

    def homogeneous_shape(self, system):
        shapes = {(n.gpu_sku.require(system, "sku"), n.gpu_count.require(system, "gpu"))
                  for n in self.nodes}
        if len(shapes) != 1:
            raise ValueError("This small replay requires a homogeneous cluster")
        sku, cards = shapes.pop()
        return sku, len(self.nodes), cards
