# 相关工作与已知覆盖

表格区分论文与固定 artifact 的行为。Wind 和 MAIFS 采用作者公开摘要/出版社摘要与书目，能确认主张范围。所检查的来源未充分公开每个约束和实现路径，对超出证据的细节标待核验。

| 研究能力 | 已有工作 | HERA 拟增加内容 | 是否真正独立 |
| --- | --- | --- | --- |
| 异构 GPU SKU、卡数弹性、AP | **Arena** 以固定形状/PP 分格，代理 plan 与调度联合；A0.1 源码具有 SKU、GPU quota、节点 locality 和调整机制。 | 将同型作业的多个 SKU 候选分别附逐 node/rank 主机包络，在确定 GPU 配置和节点前一起筛。 | 异构、弹性与 AP 已覆盖。计划约束跨主机拓扑和迁移阶段的强绑定属于待验证差异。[Arena `3](https://arxiv.org/html/2403.16125v2#S3) · [A0.1 调度](../../audit/arena/phase_a0_1/SCHEDULER_DEEP_AUDIT.md) |
| CPU/计划敏感性、GPU/CPU/RAM 分配 | **Rubick** 论文 `5/Alg.1 在 GPU 和 CPU 维度比较 slope，按 placement 选最优计划并做 plan-specific `AllocMem` 准入，SLO 和重配置也已有。R0 固定发布版主循环较窄，GPU slope 固定 `[g][1][0]`、3D 按 GPU fit 后填 CPU/RAM，不能代表论文没有机制。 | 同一个资源绑定进入 GPU/SKU/计划排序、精确节点/NUMA/PCIe 检查与过渡峰值预留，联合容量有可追溯上界和原子提交。 | 泛化联合选择并非独立。内存先验筛选相比 `AllocMem` 的附加收益要用同候选集证实。[Rubick `5/Alg.1](https://proceedings.mlsys.org/paper_files/paper/2025/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf#page=7) · [R0 release policy](../../audit/rubick/MORPHLING_POLICY.md) |
| 多维资源协调、碎片感知 placement | **Wind** 已用历史需求/完成时间预测和 Hilbert 曲线协调 CPU、memory、GPU 的多维资源放置，结合隔离、共享、抢占和优先级。不应描述为先分 GPU 后补主机资源。 | 将输入从任务级资源向量细化到同一作业多执行计划各自的 rank 级拓扑和阶段化资源需求。 | 多资源联合分配已有。逐计划的 ZeRO/Offload 与原子迁移范围在所核公开证据中未确认，不能推断其缺失。[作者摘要](https://letianruan.org/) · [EuroSys 议程](https://2026.eurosys.org/papers.html) · [Wind DOI](https://doi.org/10.1145/3767295.3803579) |
| 集成放置与资源分配 | **MAIFS** 以多智能体强化学习综合任务放置及可变资源分配，使用资源敏感性、多智能体注意力和动态协调图改善共享。 | 显式枚举有 provenance 的 execution binding 并硬核验逐域容量、迁移和失败恢复。 | 联合放置已覆盖。三维并行、Offload、NUMA/PCIe 和部署事务细节在所核摘要无法确认。[MAIFS 出版社摘要](https://www.computer.org/csdl/journal/td/2025/03/10816206/22Y5DiiflFm) · [DOI](https://doi.org/10.1109/TPDS.2024.3522333) |
| 异构 SKU、混合并行规模与 goodput | **Sia** 匹配弹性作业的 GPU 类型和卡数，用低成本 bootstrap 建 throughput/goodput 模型，支持 hybrid-parallel elastic job。 | 加入 plan-bound host 准入、网络/NUMA 和重配置峰值证据。 | GPU 配置和弹性不是差异，CPU/RAM 域内可行性需验证。[Sia SOSP’23](https://doi.org/10.1145/3600006.3613175) |
| CPU/RAM 资源敏感性与节点分配 | **Synergy** 已在同型训练集群基于 optimistic profiling 为 GPU 作业选择 CPU/内存资源，不采用固定 GPU 比例，并解决多资源分配。 | 将同一作业可替代 AP/Offload、GPU SKU/卡数反事实以及过渡占用共同编码。 | CPU/RAM 感知、按需分配已有。[Synergy OSDI’22](https://www.usenix.org/conference/osdi22/presentation/mohan) |
| 弹性重配置与增量重分布 | **Suika** 覆盖在线估计、GPU topology-aware 排序、3D DP/TP/PP expand-and-balance 搜索、D2D 增量迁移和合并重配置。 | 接入主机与链路域容量，验每阶段峰值和旧新 owner 凭证。 | 弹性重配置和 D2D 非独立，差异是联合资源守恒和可证准入。[Suika `3](https://qzweng.github.io/assets/pdf/2026.EuroSys-Suika-Wang.pdf#page=5) |
| 混合异构训练与通信重叠 | **HARP** 有异构 GPU/网络的细粒度策略、异质 1F1B、DAG 计算通信重叠。论文评测中 CPU/RAM 有固定配置。 | 初版按单作业同 SKU，后续扩展异构 rank GPU 向量。主机计划 footprint 进入集群多作业准入。 | 混合异构策略与重叠思想已有，初版有意缩小计算范围。[HARP EuroSys’26](https://kay21s.github.io/Harp-Eurosys26.pdf) |
| CPU/GPU 联合预测和调度 | **CoreTuner** 建模 CPU 核数对训练的影响及 OCCC，含多方案预测和 sensitivity 驱动的集群分配。 | 将 CPU 与 optimizer/offload/staging 角色和各 node/NUMA 的硬容量绑定，以可中止切换做验收。 | CPU+GPU 联合已覆盖；所核 ACM 摘要未确认每个 plan 的 RAM、PCIe/NUMA 与过渡事务细节。[CoreTuner ICPP’25](https://doi.org/10.1145/3754598.3754634) |

Wind 已满足广义 CPU/RAM/GPU 联合协调的先例。Rubick 论文已考虑 CPU 下的计划选择和计划相关内存准入。Arena 已有异构与弹性，MAIFS 已有联合放置，Suika 已有弹性重配置。未能公开核对的具体细节保留 UNKNOWN。[主张与否证标准](RESEARCH_NOVELTY_REVIEW.md)
