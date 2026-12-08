# HERA H1 研究决策

**建议进入 H2 的有限离线原型。** H1 完成联合资源模型、候选生成、放置、重配置与研究边界设计。现有公开数据能支持受限候选回放和一个 CPU 档位反例。完整逐节点 CPU/RAM、NUMA/PCIe 感知的调度收益尚需实机证据。

| 最终问题 | H1 决策 |
| --- | --- |
| 1. 核心算法 | **事件驱动的受限贪心**。将完整执行计划、GPU 配置、主机资源绑定与具体节点作为统一候选。先做逐节点/NUMA/GPU/链路的容量与过渡峰值准入，再以可兑现进度及切换成本排序，最终以 generation 验证的 gang 预留提交。小型 Top-K MILP 作离线对照。 |
| 2. 相对已有工作的新增机制 | Arena 已做异构 GPU、AP 与弹性；Rubick 论文已有 CPU/GPU 敏感性、计划选择与内存准入；Wind 已做 CPU/RAM/GPU 多维协调；MAIFS 已做资源分配与 placement。待验证的差异是使同一完整计划的逐域资源、拓扑、性能与切换峰值约束在排名前绑定，并随事务提交验收。尚不能主张世界优先或独立创新。 |
| 3. 最小原型 | Schema/证据摄取、严格绑定查找、逐节点可行性、CPU 档反例、A 事件逻辑离线回放与小 C 对照。第一版只考虑同作业同型 GPU，混合 GPU 先保留 schema 接口。 |
| 4. 公开画像可给什么 | Arena 的 GPU SKU/卡数/均匀布局和 PP/DP/MP 投影的已观察迭代估计，以及标量和少量测量；Rubick 已有 plan/布局/迭代读数、部分 CPU threads、Offload 机制和模型参数。相同标签不是跨框架的同一 plan。 |
| 5. 必须补测 | 完整 PlanID 对应的独占或共享 CPU quota、每节点/NUMA RAM 峰值与 pinned buffer、GPU 显存、实际 PCIe/Host DRAM/fabric 带宽及干扰、执行计划对应的真实异构吞吐和 checkpoint/迁移/重编译临时占用与耗时。 |
| 6. 是否进入 H2 | **GO（限离线原型和小规模配对标定）**。待某一完整 workload/plan 录到可验证的 CPU/RAM/拓扑包络，以及对应 GPU/plan 比较后，再开放真实联合放置。若相对于论文级强基线效果等价，降低创新主张。 |

## 可审阅证据

- 1 卡 LLaMA-2-7B Offload+GC 的两个已测 CPU 档分别对应 66 s 和 46 s，4 卡 `221` 的已测行为 5.107 s。在来源给出的两延时之间选择 SLO 区间，线程档 2 和 4 导致卡数与计划同时改选。这个反例只证明已观察配置下的 CPU 决策，RAM 与硬件域缺测时保持 UNKNOWN。[联合放置反例](JOINT_PLACEMENT_ALGORITHM.md) · [最小验证](MINIMAL_VALIDATION.md)
- 关于多资源、层级 PlanID、SKU 特定标定和可承诺上界的共用接口已具体化。重配置时保留旧 owner 直至新 generation 经全体 rank 核验并提交，逐域峰值随窗口单独入账。[统一模型](UNIFIED_RESOURCE_MODEL.md) · [JSON Schema](RESOURCE_SCHEMA.json) · [重配置](ELASTIC_RECONFIGURATION.md)

## 交付索引

| 范围 | 文件 |
| --- | --- |
| 模型 | [统一资源与计划](UNIFIED_RESOURCE_MODEL.md)、[Schema](RESOURCE_SCHEMA.json) |
| 搜索 | [计划生成](PLAN_GENERATION.md)、[空间控制](SEARCH_SPACE_CONTROL.md) |
| 性能 | [多资源关键路径](MULTI_RESOURCE_PERFORMANCE_MODEL.md)、[标定](EVIDENCE_AND_CALIBRATION_PLAN.md) |
| 调度 | [联合放置](JOINT_PLACEMENT_ALGORITHM.md)、[算法比较](ALGORITHM_COMPARISON.md)、[弹性状态机](ELASTIC_RECONFIGURATION.md) |
| 论文边界 | [相关工作](RELATED_WORK_GAP.md)、[新颖性审查](RESEARCH_NOVELTY_REVIEW.md) |
| 验证 | [CPU-only 最小验证](MINIMAL_VALIDATION.md) |

基线为 Arena `87b09e9109158e351803a940ef089b75d581485a`、Rubick `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`、Arena A0.2 `de9aef2e35fe229688a81f50016e86eb15935d3f`，以及 Rubick R0 `codex/rubick-r0-source-audit` 的 `8c606784cb4be4995af2e9f1f63ec8b66986f3cf`。H1 在设计交付后结束，等待人工审核。
