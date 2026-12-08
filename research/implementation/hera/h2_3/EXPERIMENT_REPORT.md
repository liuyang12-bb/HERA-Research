# HERA H2.3 完整作业集合评估

H2.3 基于 H2.2 固定提交 `d8d05cc97a3015fbe249ef45e8ca925003a32b0e`，沿用同一候选生成器、放置检查、H2.1 账本和三种策略。事件模拟器增加了 drain 终止状态和实际观察终点。评分公式与基础权重沿用 H2.2，两个消融只通过配置覆写对应项。

## H2.2 完整集合复现

以原场景、原种子、原 10 个顺序运行 12 秒窗口与 100 模拟秒 drain。Sequential 与 HeraJoint 均完整完成每条 trace，B 每条 4 个作业、C 每条 5 个作业。下表的秒均为模拟秒，均值先按 trace 计算，再对 10 条 trace 等权平均。

| H2.2 场景 | 平均等待 Seq → Joint | 平均 JCT Seq → Joint | 平均 makespan Seq → Joint | JCT 改善 / 持平 / 退化 |
| --- | ---: | ---: | ---: | ---: |
| B 碎片 | 1.6500 → 0.6875 | 7.4000 → 6.4375 | 13.70 → 11.85 | 5 / 5 / 0 |
| C 竞争 | 1.2800 → 1.0000 | 6.8800 → 6.6000 | 13.60 → 13.10 | 2 / 8 / 0 |

12 秒窗口中，B 的平均完成数为 3.2 → 3.7，C 为 4.1 → 4.2。GPUOnly 保留原单首选行为，C 的 `competition-03` 在事件堆耗尽后剩 1 个 pending，完整集合 JCT 和 makespan 留空。主结果使用两种可回退/联合策略。 [逐 trace 指标](../../../../experiments/hera/h2_3/results/trace_metrics.csv) · [逐作业结果](../../../../experiments/hera/h2_3/results/job_metrics.csv)

### H2.2 消融和实际放置

| 配置 | 唯一覆写 | 12 秒窗口的复现结果 |
| --- | --- | --- |
| NoFragmentation | 碎片权重设为 0 | B、C 各 10/10 的启动数、逐作业启动与完成时刻、需求阻塞指标与 Sequential 一致 |
| NoCpuRamCost | CPU 与 RAM 费用权重设为 0 | B、C 各 10/10 在上述指标上与完整 HeraJoint 一致 |

`fragmentation-00` 中，关掉碎片费用时，`flex` 在 `a-rich` 占一张 A40，`gang` 等到第 9 秒才启动。完整 Joint 和 NoCpuRamCost 把 `flex` 放到 `b-compact`，`gang` 在第 1 秒获得双 A40 并于第 5 秒完成。完整集合 JCT 从 7.75 降到 5.75 秒，makespan 从 13 降到 9 秒。`competition-06` 中，相同的放置改变使 `gang` 从第 13 秒提前到第 1 秒启动，整批 makespan 从 17 降到 13 秒。两组 H2.2 trace 主对照中观察到的 Plan ID 改变数均为 0，收益来自探针费用保留可行放置。

关闭 CPU/RAM **评分费用**只去掉显式定价。硬准入和需求探针继续检查 CPU、Host RAM、VRAM、NUMA 与链路，因此 NoCpuRamCost 仍可体现 CPU/RAM 感知。原 `cpu-choice` 继续作为回归用例：`FAST` 需要 10 GiB per rank，而对应 A100 NUMA 子池只有 8 GiB，空集群也失败。同一 GPU 映射下，`FALLBACK` 相比 `OFFLOAD` 更快（2.50 对 2.75 秒/步）、CPU 更低（1,200 对 1,500 mCPU）、Host RAM 同为 3 GiB，并省去 2 GB/s PCIe 需求。 [消融和原始日志](../../../../experiments/hera/h2_3/results/summary.json) · [输入与支配关系](../../../../experiments/hera/h2_3/results/inputs.jsonl.gz)

## 两个均可行的计划 · SYNTHETIC_FIXTURE

两例使用原 H2.2 小集群的 `b-compact`。前景作业的允许放置域为该节点的两张 A40，节点容量为 4,000 mCPU、8 GiB Host RAM。独立 A100 背景作业也进入整批指标。时刻 0 的队列为 `focus`、`peer`。每例两种候选共用同一 workload、全局 batch 8、剩余两步，以及同一组物理 GPU 替代放置。单候选均使用一张 A40、10 GiB GPU VRAM，无链路预留。两个 Plan 在空集群和该决策时刻均为 PASS。

| 竞争维度 | Sequential 首选 | HeraJoint 首选 | 按各自首选提交后余量（CPU / Host RAM / A40 槽） |
| --- | --- | --- | --- |
| CPU | `cpu-fast`，1.75 秒/步、3,400 mCPU、2 GiB | `cpu-light`，2.25 秒/步、800 mCPU、2 GiB | 600 / 6 GiB / 1 → 3,200 / 6 GiB / 1 |
| RAM | `ram-fast`，1.75 秒/步、1,000 mCPU、7 GiB | `ram-light`，2.25 秒/步、1,000 mCPU、2 GiB | 3,000 / 1 GiB / 1 → 3,000 / 6 GiB / 1 |

- **CPU 例。** `peer` 需要 1,800 mCPU、2 GiB。Fast 使它等到 3.5 秒，Light 让它与 `focus` 在第 0 秒并行。尽管 `focus` 的完成从 3.5 延至 4.5 秒，整批平均 JCT 从 **4.3333** 降至 **3.5000** 秒，makespan 从 **7.5** 降至 **4.5** 秒。Fast 会阻塞三个探针，Light 保留三者。只去掉碎片费用会选回 Fast，只去掉 CPU/RAM 费用仍选 Light。 [CPU 决策日志](../../../../experiments/hera/h2_3/results/cpu_demo.json)
- **RAM 例。** `peer` 需要 1,000 mCPU、4 GiB。Fast 留 1 GiB，`peer` 等到 3.5 秒；Light 留 6 GiB，`peer` 在第 0 秒启动。整批平均 JCT 从 **4.5000** 降至 **3.6667** 秒，makespan 从 **8.0** 降至 **4.5** 秒。Fast 会阻塞 RAM 和混合探针。本例两种消融分别变更一个机制后仍选 Light：单独的探针损失，或单独的 RAM 费用差，均足以抵消 Fast 的进度优势。 [RAM 决策日志](../../../../experiments/hera/h2_3/results/ram_demo.json)

流程按同一作业的速度、CPU、RAM、VRAM、GPU 数和带宽比较了相同 GPU 映射上的方案。在这两个例子中，Fast 在时间上占优，Light 在对应 host 资源上占优，属于真正的权衡。两个 DEMO 中 Joint 更早占满两个槽，整个 drain 的探针阻塞均值反而提高。该指标以试探需求判定可放置性，运行前的边际选型和整段运行的阻塞均值有不同含义。

## 有界成组评估 · SYNTHETIC_FIXTURE

冻结 [场景与种子](../../../../experiments/hera/h2_3/design.json) 后运行 4 类 × 10 组独立生成轨迹。每条含 4 或 5 个作业，抽样变更前景工作类型、1–3 个剩余步数、实际到达顺序以及 0、0.5、1、2 秒到达间隔，按实际工作类型、步数和时间去重。使用每 Plan 24 个放置、128 个搜索分支、Top-K 24。每对比较固定候选、性能、搜索预算、输入资源和准入，本轮调度状态随各自选择演化。新场景的每个物理候选在空集群均 PASS，实际失败均来自并发期间可用资源不足。

新场景固定 CPU、RAM、混合三类探针，各一个模板、同样权重，先于 trace 生成。探针不会读取后续到达或真实完成事件。CPU 紧张组实际收到 21 个 CPU 类、15 个混合类、0 个 RAM 类前景请求，展示了探针与实际负载比例不一致的情况。宽松/紧张的预算只改目标节点，其他节点和物理设备相同。固定评分窗口 4 秒，CPU/RAM/带宽/碎片/重配置权重依次为 0.15/0.20/0.05/0.75/0。

| 条件 | 目标 mCPU / GiB | 平均等待 Seq → Joint | 平均 JCT Seq → Joint | 平均 makespan Seq → Joint | JCT 改善/持平/退化 | makespan 改善/持平/退化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 均宽松 | 7,200 / 16 | 0.3900 → 0.4200 | 3.7475 → 3.8375 | 8.250 → 8.450 | 0 / 6 / 4 | 0 / 8 / 2 |
| CPU 紧张 | 4,000 / 16 | 1.0450 → 0.7462 | 4.7875 → 4.6487 | 10.650 → 10.050 | 4 / 3 / 3 | 4 / 6 / 0 |
| RAM 紧张 | 7,200 / 8 | 1.3425 → 0.7112 | 4.3825 → 4.0563 | 9.025 → 8.125 | 7 / 2 / 1 | 5 / 4 / 1 |
| 混合竞争 | 4,000 / 8 | 1.1612 → 0.7413 | 4.3825 → 4.1975 | 10.050 → 9.500 | 4 / 4 / 2 | 4 / 4 / 2 |

两主策略均完整完成每条新 trace。4 个条件合计，JCT 改善 **15**、持平 **15**、退化 **10**；makespan 改善 **13**、持平 **22**、退化 **5**。成对启动的作业中，Plan ID 改变数按四条件分别是 6、9、14、10。窗口指标、两种消融完整集合和固定窗口的结果、每个 trace 的三类结局均已归档。 [配对明细](../../../../experiments/hera/h2_3/results/paired_metrics.csv) · [汇总](../../../../experiments/hera/h2_3/results/summary.json)

![H2.3 配对 JCT 和 makespan 差值](../../../../experiments/hera/h2_3/results/paired_deltas.svg)

- **改善。** `cpu_tight-07` 的两份前景 CPU 作业起初一起等待。Joint 选 Light，让第二份从 5.25 秒提前到 0 秒，后续两个 peer 也提前启动，平均 JCT 降 1.80 秒，makespan 降 2.0 秒。`ram_tight-06` 和 `mixed-01` 也由降低前景资源需求换来并发。两组 makespan 分别降 2.5 和 3.25 秒。
- **退化。** `loose-09` 的两个一步作业即使用较慢计划也满足 4 秒评分窗口，进度项打平。Joint 选 Light 降低 CPU 费用，但增加了 GPU 槽位的占用时间。第一个前景作业延后 0.5 秒释放 GPU，下一份 peer 随之晚启动 0.5 秒，整批平均 JCT 增加 0.40 秒、makespan 增加 1 秒。宽松组关闭探针费用仍得到同样平均 JCT、等待和 makespan，关闭 CPU/RAM 费用时这三项恢复为 Sequential 结果。`ram_tight-01` 中两个前景作业已能并发且占满槽，降低前景 RAM 后也容纳不了第三份作业，makespan 同样增加 1 秒。
- **持平。** `mixed-08` 中，Joint 让长 CPU peer 提前 3 秒，另两份作业各延后 1 秒，慢计划自身也多用 1 秒。平均 JCT 持平，最后完成时刻提前 1.25 秒。单独看任一指标会漏掉这类不同方向的影响。

## 公开画像投影

H2.1 两个 Adapter 继续校验固定 CSV。Arena 验证 5,092 条存档可读取，保留 SKU、原生 PP/DP/MP 与时延状态；Rubick 有 576 条画像记录，其中 `llama7b_bsz16` 目标文件有 21 条公开配置。17 条有效候选全部参与投影，4 条被排除（源文件第 3、16、17、18 行），原始时间为 0 且状态为 INVALID。此次无歧义行，代码有独立歧义过滤。评估每一个有效秒/步断点，阈值下先满足时延，再取 GPU 数最小者，同卡数按实际时间更短排序。

| 阈值区间（秒/步） | 上限 2 线程/GPU | 上限 4 线程/GPU |
| --- | --- | --- |
| <1.165 | 无档位满足 | 无档位满足 |
| [1.165, 1.803) | 32 GPU `244` | 同左 |
| [1.803, 5.107) | 16 GPU `441` | 同左 |
| [5.107, 46) | 4 GPU `221` | 同左 |
| [46, 66) | 4 GPU `221` | 1 GPU `zero-offload+gc`（46 秒/步） |
| ≥66 | 1 GPU `zero-offload+gc`（66 秒/步） | 1 GPU `zero-offload+gc`（46 秒/步） |

配置线程/GPU 保持原单位，CPU 配额、Host RAM、GPU SKU、VRAM、链路与部署可行性保持 UNKNOWN。此档位分析计作公开读取/投影验证，调度试验数为 0。 [所有断点和查询键](../../../../experiments/hera/h2_3/results/rubick_thresholds.csv) · [原始记录和排除原因](../../../../experiments/hera/h2_3/results/public_profiles.json)

## 指标、开销与复现

完整集合 JCT 为各作业完成减提交后的均值，等待为启动减提交，makespan 为最后完成减最早提交。100 秒 drain 在事件耗尽时记录 `COMPLETE` 或 `BLOCKED`，存在上限之后的事件时记录 `SAFETY_LIMIT`。每条还保留 pending、running 和未到达请求，未完成 cohort 的三项主指标留空。`completed_subset_mean_jct_seconds` 仅是固定窗口等场合的补充。不同策略的差值按同一 trace 比较，表中方向采用 1e−9 秒的持平容差。

`demand_blocking_score` 为已知探针类别中阻塞权重占比的时间加权平均。GPU/CPU/RAM 比例是 **预留资源占用**。窗口用 12 秒，完整 drain 用实际观察时间。调度轮 CPU wall-clock 另计，涵盖检查、评分、账本事务及轻量快照记录。成组 drain 的平均每条 trace 调度开销，宽松为 **8.85 → 28.64 ms**，CPU 紧张 **8.97 → 31.55 ms**，RAM 紧张 **9.66 → 27.80 ms**，混合 **9.35 → 28.25 ms**。逻辑时钟未扣除这项开销。候选生成与整个 runner 的耗时独立保存。

共归档 62 条合成 trace、536 次策略/模式运行。公开投影结果与合成模拟结果使用独立文件。115 项 CPU-only 测试通过，包括 11 个新回归。独立复算了全部 536 次运行的逐作业完成状态和 cohort 指标，并逐条比对原 H2.2 的 60 次固定窗口结果。成绩只覆盖此次有限合成设计；公开档位给出观察值，CPU wall-clock 为运行本原型的实测耗时。报告中的训练等待、JCT 和 makespan 来自合成模拟。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -v
python -B -X utf8 -m experiments.hera.h2_3.run_evaluation --out experiments/hera/h2_3/results
# 可选加 --plots 生成配对 SVG，需安装 matplotlib
```

[冻结配置](../../../../experiments/hera/h2_3/design.json) · [样本、初始可行性、候选和探针](../../../../experiments/hera/h2_3/results/inputs.jsonl.gz) · [轮次与资源决策日志](../../../../experiments/hera/h2_3/results/replay_logs.jsonl.gz) · [逐作业 CSV](../../../../experiments/hera/h2_3/results/job_metrics.csv) · [全部产物](../../../../experiments/hera/h2_3/results/)
