# Cluster schema v1

The small scenario represents four nodes, each with two V100 slots, for eight simulated devices. Node IDs are `n0` through `n3`. Each node also has a synthetic 8,000 millicores and 32 GiB host RAM. The HERA projection uses 16 GiB VRAM per GPU and a 9 GiB claim per job. Through the shared schema, node ID, GPU SKU and GPU count are available to all systems. CPU and host RAM fields are enforceable only through HERA's ledger in this replay. NUMA, PCIe and network capacity are UNKNOWN for this fixture because it supplies no capacity or link bindings. The common plan does not request link constraints.

| Adapter | Physical mapping | Exposed accounting |
| --- | --- | --- |
| Arena | Four native `Node` objects and eight native `GPU` objects. Locality uses the two-card V100 node capacity. | Exact simulated device IDs, node set, locality vector and GPU count. |
| Sia | Azure V100 profile class and four two-card simulated nodes. The two-card catalog supplies allowed node/GPU shapes to the upstream builder. | Per-node replica counts and GPU SKU. Individual device IDs are UNKNOWN. |
| Gavel | Eight V100 worker slots registered in groups of two workers per simulated server. | Worker IDs and server grouping from native registration. |
| HERA | Four H2.8 inventory nodes with CPU, host RAM and GPU VRAM evidence and an indexed ledger. | Device IDs, node and lease-backed resource claims. |

The Sia adapter supplies shapes (1,1), (1,2), (2,4), (3,6), (4,8), where each pair denotes nodes and GPUs. The upstream simulator supplies stock tables for four or eight cards per node. This new two-card input table prevents the policy from evaluating phantom one-node four/eight-GPU placements while keeping native optimization intact. The Arena stock smoke uses its own larger inventory and is kept outside the shared replay.
