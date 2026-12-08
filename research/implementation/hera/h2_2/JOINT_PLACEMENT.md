# 联合节点放置

`JointPlacementOptimizer` 将执行 Plan 的抽象节点角色绑定到物理库存。单个角色需要相同 GPU SKU 的规定设备数，不同角色使用不同节点。先排候选节点数量较少的角色，同数时大 gang 优先；角色内按安放后剩余 SKU 槽数和 node ID 枚举，设备 ID 排序稳定。此枚举使用有限最紧匹配优先，有资源压力时由联合评分在留下的具体候选间选择。

| 维度 | 物理绑定和检查 |
| --- | --- |
| GPU / VRAM | GPU ID 全局唯一且空闲，核对实际 SKU、rank 数和每卡 VRAM |
| CPU | rank 或节点资源条目解析到约定的 mCPU 父池，明确 NUMA 时同时计子池 |
| Host RAM | 按节点和明确 NUMA 域分别核验 peak bytes，与 VRAM 分开 |
| NUMA | 已有分区时用 GPU 本地域。严格本地意图下，未知映射走 H2.1 `UNKNOWN` 路径 |
| PCIe | Host Offload 或需 PCIe 的 Plan 绑定设备根链路，H2.1 检查共享池及已占用容量 |
| 跨节点链路 | 显式路由列出该组节点的共享域；H2.2 追加核验有正值证书的 NETWORK 域覆盖整个 gang |
| 原子提交 | 所有角色、资源和共享链路通过同一 H2.1 `AllocationCandidate`、同一租约提交 |

路由应由拓扑提供方声明。连接性检查从任一放置节点扩展可连通的已绑定共享域，未覆盖的跨节点 gang 为 `UNKNOWN`；若存在明确硬失败，结果仍为 `FAIL`。共享域容量用 bytes/s。H2.2 不推断未公布的路径、网络穿越延迟或 NUMA 站点。

实验 B 的合成库存含 A40 与 A100。`a-rich` 有 2 张 A40、8,000 mCPU、24 GiB RAM，分成两个 NUMA 子池。`b-compact` 有 2 张 A40、4,000 mCPU、8 GiB RAM，使用统一池。`c-accelerated` 有 2 张 A100、6,000 mCPU、16 GiB RAM，也有两个 NUMA 子池。两张 A40 的 gang 每 rank 用 3,000 mCPU 和 7 GiB RAM，只能在空闲的 `a-rich` 上找到整组。本结构由 [合成 fixture](../../../../experiments/hera/h2_2/fixtures.py) 声明。它能分别检查跨节点网络、NUMA 约束及紧凑放置给后续 gang 留下的选择。
