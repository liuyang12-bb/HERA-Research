# HERA H2.9.1 summary

| 验收问题 | 核验结果 |
| --- | --- |
| Arena 原生调度器是否接入？ | 是。官方 Simulator、Crius Scheduler、原生 AP 和原生画像均已运行。另完成一项使用官方库存的单作业测试。 |
| Sia 原生调度器是否接入？ | 是。官方 Cluster、SiaPolicy、自适应应用模型和 CBC 求解器均已运行。四台双卡节点使用显式 GPU 形状表。 |
| Gavel 原生调度器是否接入？ | 是。官方模拟器使用吞吐量感知的 max-min fairness 和实际 worker assignment。原生矩阵和共同矩阵分别回放。 |
| 三套系统是否使用相同 workload？ | 共用 12 个 Job ID、到达顺序和 8 个模拟 V100 槽位。原生模型、图像/序列数据语义和训练停止规则各自保留。 |
| 哪些性能数据可以直接比较？ | Gavel 和 HERA 的共同模式使用相同的 optimizer step 数、单卡性能输入和负载，两者可对照模拟 JCT、等待时间和 makespan。 |
| 哪些数据只能在各系统原生模式下解释？ | Arena 每迭代时间及 samples/s、Sia 的统计 Goodput、Gavel 原生矩阵 throughput 和各自的 JCT。GPU 资源占用和调度开销需同时引用具体计量边界。 |
| HERA 是否保持原有逻辑？ | 是。H2.8 源码、评分权重与硬准入保持原样。共同回放关闭两个墙钟搜索时限以复现搜索轨迹，并保留候选数、放置数等计数预算。 |
| 是否能获得完整逐作业结果？ | 是。五种系统/模式组合均记录 12 项作业的提交、首次分配、完成和资源释放。Sia 暴露每节点 replica 数，单卡 ID 保持 UNKNOWN。 |

共同模式是单一 GPU SKU 的小规模合成模拟。Host 资源在共同模式中宽松。因此这里只验证了适配器、测量口径与回放一致性。原生模式保留各系统的 workload 和模型假设。不存在可用于三套原生基线排名的同口径 JCT 数据。

[完整回放报告](SMALL_REPLAY_REPORT.md) · [公平性审计](BASELINE_FAIRNESS_AUDIT.md) · [适配器架构](ADAPTER_ARCHITECTURE.md) · [版本与许可证](BASELINE_VERSION_MANIFEST.md) · [原始结果](results/summary.json)
