# Rubick R0 研究决策

**Rubick 的公开性能模型可在 CPU 复现，固定发布版的主策略尚不能证明 GPU、CPU、Host RAM 真正联合优化与原子准入。** 本阶段固定 Rubick `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`，从 Arena A0.2 提交创建独立研究分支。

CPU 复跑两模型 96 点，用原 BERT 历史系数重放验证脚本，用原 Application 验证精确查表、GA fallback、缺布局插值。覆盖表区分 539 条 placement profile、37 条校准行与 1,228 条 workload requests。两类画像合计 572 条有限正值，缺逐行 GPU SKU、物理带宽和 RAM 峰值。 [覆盖表](PROFILE_COVERAGE.csv) · [CPU 结果](CPU_MODEL_PROBE.json)

| 问题 | 结论 |
| --- | --- |
| 1. 联合调度 | CPU/GPU/network 网格存在。Simulator Morphling 主策略用 `[g][1][0]` 及 GPU slope，3D 仅做 GPU fit 后扣 CPU/RAM，不能保证多资源可行性；默认 live allocator 在固定树的装配不完整。 |
| 2. RAM 的作用 | 节点容量、请求与账本字段。3D 路径按默认单位扣减，Host RAM 不参加预测目标，也未贯穿所有准入检查。 |
| 3. CPU 与计划 | Offload optimizer 受 `P/(G·threads_per_gpu)` 影响。普通 DP/ZeRO-DP 的公开模型没有这个线程项。执行时的 CPU ID/线程预算与准确分配条件需证据。 |
| 4. Offload 能否移植 | 可以借鉴 CPU update/PCIe/通信分解。Arena 的执行栈和校准域不同，实际系数与资源需求要重新测。 |
| 5. 复用模型 | 优先复用相同域内的预测模块分解、profile 索引、有限策略枚举和归一收益。区分同步网络、PCIe 和主机内存带宽。 |
| 6. Arena 接口 | 扩展 `Job/ResourceQuota`、`Cell/PipelinePlan`、`DatabaseQuerier`、`Scheduler/ResourceInterface` 和 `Node`，加入计划 ID、逐节点 CPU/RAM/拓扑、预测来源与跨阶段提交。 |
| 7. 首批计划 | 保留有证据的 DP 与均匀 DP/TP/PP，加 GA/GC/ZeRO-DP 策略标签。Offload 以受限后端和主机标定为准入前提。 |
| 8. CPU-only 第一版 | 可设计和验证 schema、查询、受限回放、资源账本、启发式与离线优化对照。实证联合性能须补可比较资源实测。 |
| 9. GPU 验证项 | 异构 SKU × 计划和 placement 实测；CPU threads/RAM/PCIe/NUMA 敏感性；checkpoint、reshard、冷/热编译、失败恢复与峰值。 |
| 10. 三种算法 | 事件驱动受限贪心；Pareto+多资源影子价格；top-K 约束优化作为小规模对照。 |

[下载和环境](DOWNLOAD_MANIFEST.md) · [代码地图](REPOSITORY_MAP.md) · [性能公式](PERFORMANCE_MODEL.md) · [资源敏感性](RESOURCE_SENSITIVITY.md) · [资源账本](RESOURCE_LEDGER.md) · [重配置](RECONFIGURATION.md) · [Arena/Rubick 对照](ARENA_RUBICK_COMPARISON.md) · [HERA 资源模型](HERA_RESOURCE_MODEL.md) · [算法选项](HERA_ALGORITHM_OPTIONS.md) · [复现步骤](EXPERIMENT_REPRODUCIBILITY.md)

R0 交付源码定位、可复跑数据查询与设计边界，等待人工审核。
