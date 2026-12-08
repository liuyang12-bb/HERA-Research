# 新颖性审查与否证条件

**当前判断为尚未证明独立研究贡献。** 目标是提出可证伪的计划绑定机制，而不是把已有的 CPU/RAM 分配、GPU profiling、placement 或重配置换名。仅发现某公开 artifact 漏实现论文功能，不能支撑优先权或创新。[相关工作逐项对比](RELATED_WORK_GAP.md)

## 已覆盖的表述

- “首次 GPU 异构下弹性 AP”已有 Arena、Sia、Suika，与 HARP 的异构训练规划交叠。
- “首次用 CPU/RAM 影响训练资源”已有 Synergy、CoreTuner，Wind 有 CPU/RAM/GPU 多维需求与放置，MAIFS 有联合分配和 placement。
- “首次 CPU 参与执行计划选择并校验内存”在 Rubick 论文 `5 已描述，Figure 7 还展示 CPU 线程对 Offload 的实测差异。R0 发行代码较简化，不能作论文功能不存在的证据。[Rubick `5](https://proceedings.mlsys.org/paper_files/paper/2025/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf#page=6)
- “首次重配置/状态迁移/计算通信重叠”与 Suika、Arena、HARP 的机制重叠。事务、CAS、checkpoint、预留和 Pareto 均为已有机制。[Suika `3.3](https://qzweng.github.io/assets/pdf/2026.EuroSys-Suika-Wang.pdf#page=9) · [HARP](https://kay21s.github.io/Harp-Eurosys26.pdf)

## 待验假设

| 假设 | 对照和最少证据 | 否证/降级条件 |
| --- | --- | --- |
| H1. 先按逐节点主机与拓扑包络筛完整 GPU/Plan 选项，可发现先固定 GPU shape 再选计划所丢掉的可行解。 | 同一 workload、同一个候选池和预算，以 CPU-aware 多方案、Rubick 论文式 CPU slope + plan-specific AllocMem，以及带 exact plan requirements 的竞争方案为对照。加入资源不足导致 GPU SKU、数量、计划或落点反事实的实机样本。 | 增益在复现论文级 Rubick、启用回溯或给强基线同样证据后消失；只剩未验证缺测范围或更偏向原型的策略。 |
| H2. 逐 NUMA/PCIe/网络域证据约束会改善 placement，超出任务级资源向量和 GPU 局部性。 | 对照 Wind/MAIFS 已确认能力，先允许对照读取同一节点 CPU/RAM 与 GPU SKU，再逐步加入 rank/topology。测试共置瓶颈、合法备用位置和同一候选的分位 SLO。 | 在相同输入约束下普通 placement 已得到等价结果；新增只有不能转化为错误放行或性能收益的架构描述。 |
| H3. 同计划身份贯穿 steady 与 transition 后，可避免缩扩容/切换时的主机峰值超额与空转。 | 比较完整重启与已知增量迁移，在同一 old/new plan、压力和 epoch 下测失败率、开销、回滚正确性及暂态资源。考虑 Suika D2D。 | 峰值约束不改决策或强基线已有等同语义；增加的保守性使可用分配率显著减少且无法靠合法的证据收紧恢复。 |

## 论文主张上限

可主张的方向是将“每个可核验完整 plan 的逐域资源包络、资源敏感性能和有向切换代价”传递到同一个 admission/placement/transition 模型。还需要证明相对于已有的联合方法，新绑定带来可复现的可行配置或更低错误放行，并区分收益来自更强输入、放置算法还是迁移约束。

对 Wind、MAIFS 和 CoreTuner 所核范围以公开摘要及条目为主。缺完整论文/实现证据的机制一律未证实。提交投稿主张前应继续取得全文核查，若已满足同机制则改为可复现实证/整合工作。Rubick 原版公开实现与论文算法须作为独立对照记录。[最小验证](MINIMAL_VALIDATION.md)
