# HERA H2.5 审核摘要

H2.5 建立了单 GPU 的真实 PyTorch 训练采集与可复现的 HERA 画像回放。共 **54 条成功实测**，含两种 CNN 的 36 条正式单跑、6 条共置成员画像、9 条 Transformer 正式单跑及 3 条最小验证。在本阶段的单 RTX 3060 Laptop GPU 上采集，公开归档还保留 14 次未产出画像的尝试及原因。

1. **模型资源差异。** 同一 CIFAR-10 子集和 batch 32 下，MobileNetV2 对照配置的 CPU 时间为 0.906 秒/十步，ResNet18 为 0.484 秒；job commit 峰值为 1,835 和 1,994 MiB。两种模型的 worker 1 都增加了约 330 MiB 树 RSS。
2. **计划取舍。** microbatch 16 → 8 下，两种 CNN 降低了 VRAM 峰值，也提高了步时。显式 pin 缩短了 H2D 区间，端到端步时中位数未下降。以固定 BatchNorm 统计和数值检查约束批次语义。
3. **共置与限制。** 三次共置的两个作业均有个体稳态时延增长，整批稳态 makespan 中位数由顺序运行之和的 2.445 秒降到 2.050 秒。4,320 MiB 共享 commit 对照未能完成。CPU/GPU 共享、WDDM 和内存约束在共置路径同时存在，尚不能单独归因。Windows 未测得的 CPU throttling、NUMA 内存分布和 pinned 总量保持 UNKNOWN。
4. **候选接入。** RealProfileAdapter 对 Workload、Plan、GPU 和 Placement 的确切绑定聚合，CandidateGenerator 生成 12 个有真实计时的候选。仅用观测数据时全部保持 UNKNOWN，单独的条件回放合同产生两种硬资源过滤场景。
5. **策略结果。** 宽松预算的条件回放中，Pressure-Gated 和 Opportunity-Aware 的平均 JCT 均为 3.0857 秒，Static Cost 为 3.2085 秒。两者与 Sequential 持平；在两个紧预算场景四种策略都持平。数值属于单 GPU 画像驱动仿真。

138 项 CPU-only 测试、54 条真实画像的 JSON Schema 与语义检查、原始采集器代码摘要和 SHA-256 清单均已验证。

[训练实测](TRAINING_MEASUREMENT_REPORT.md) · [共置实验](CONCURRENCY_REPORT.md) · [单 GPU 回放](REAL_PROFILE_REPLAY.md) · [配置与复现](REAL_WORKLOAD_MATRIX.md) · [画像覆盖](REAL_PROFILE_COVERAGE.csv) · [SHA-256 清单](../../../../experiments/hera/h2_5/results/SHA256SUMS.txt)
