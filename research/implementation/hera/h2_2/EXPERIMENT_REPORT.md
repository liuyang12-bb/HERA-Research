# HERA H2.2 CPU-only 实验

## 复现与统计口径

[回放脚本](../../../../experiments/hera/h2_2/run_replay.py) 从固定种子对排好序的作业标识做无放回排列采样，每个场景 10 个不同到达顺序。Arena 和 Rubick 存档回放各 10 个，Rubick CPU 档位投影再做 10 个。B 和 C 各 10 个序列 × 3 种策略，共 60 次调度回放。合成时钟间隔 1 秒，窗口 12 秒，所有作业需要 2 步。评分窗口与权重记录在 [配置](../../../../experiments/hera/h2_2/policy_weights.json) 及每次结果中。

准入率为窗口内已启动数 / 提交数；未完成数包含仍排队和仍运行。JCT 是已完成作业的完成时刻减提交时刻，先按每次回放计算均值，再按序列求平均；策略的完成集合可能不同。GPU 利用率是占用槽位时间 / 总槽位时间。CPU 和 RAM 类似，分母分别为 mCPU 配额时间及 host bytes 容量时间。NUMA 子池不重复计入分母。碎片为已知探针的加权阻塞比例，按逻辑时间平均。UNKNOWN 率的合成分母是各轮候选评估次数；公开存档用所检查的候选，CPU 档位用各模式和作业的完整准入决策。

算法延迟取本机 CPU 的 `perf_counter_ns`，覆盖共享检查、策略评分和原子提交；附表的中位数 / p95 先按每条 trace 的各轮计算，再在 10 条 trace 上取均值。候选生成时延独立记录。该项会随运行机器和背景负载变化。复跑校验中按租约的首次出现顺序归一化 H2.1 生成的随机租约 ID，保留各处对同一租约的引用关系。异构 workload 无共同 goodput 语义，`total_goodput = null`。详细字段见 [汇总 JSON](../../../../experiments/hera/h2_2/results/summary.json) 和 [逐序列 CSV](../../../../experiments/hera/h2_2/results/synthetic_metrics.csv)。

## Arena / Rubick 公开存档回放

Arena 的 [AP_PROFILE_COVERAGE.csv](../../../audit/arena/phase_a0_2/AP_PROFILE_COVERAGE.csv) 与 Rubick 的 [PROFILE_COVERAGE.csv](../../../audit/rubick/PROFILE_COVERAGE.csv) 由各自 H2.1 Adapter 校验文件摘要并读取。Arena 来自 5,092 条存档，Rubick 有 576 条画像记录。回放在每侧选择 4 个工作负载，每个保留最多 12 条正值、无时延歧义的有限记录。Arena 固定保留 Wide ResNet 1B、batch 512、4 GPU、PP/DP/MP = 2/2/1 三种 SKU 的对应原始估计行，其余作业保留有适用状态的查询行。Rubick 选 `PUBLISHED_PROFILE`。逐条记录只用于其自身模型和查询键。

| 来源 | 到达排列 | 检查记录数（含重复到达序列） | 严格准入 | 完成 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arena | 10 | 390 | 0% | 0 | 100% |
| Rubick | 10 | 480 | 0% | 0 | 100% |

缺口包括完整物理 Plan/placement 绑定、CPU quota、Host RAM 和 VRAM 峰值、链路预留。Rubick 回放选中的每条记录还缺 GPU SKU。JCT、goodput、利用率、碎片和实际调度延迟留空。检查耗时独立显示。Arena 示例查询键中 `2_a10_2_n_2_d`、`2_a40_2_n_2_d`、`2_a100_2_n_2_d` 的估计分别为 28.3756、22.5592、17.0093 秒/迭代，对应同一作业的三条原始估计。结果文件保留原始查询信息和量纲。[Arena 回放](../../../../experiments/hera/h2_2/results/arena_public.json) · [Rubick 回放](../../../../experiments/hera/h2_2/results/rubick_public.json)

## 实验 A · CPU 档位改变 GPU 数量和计划

Rubick `llama7b_bsz16` 的 `simulator/traces/llama7b_bsz16/placements.csv` 公共记录。审计 CSV 保留以下原文件行号和原始策略。

| 原始行 | placement | GPU 数 | 配置线程/GPU | Plan | 秒/步 |
| ---: | --- | ---: | ---: | --- | ---: |
| 21 | 1 | 1 | 2 | `zero-offload+gc` | 66 |
| 22 | 1 | 1 | 4 | `zero-offload+gc` | 46 |
| 10 | 4 | 4 | 2 | `221` | 5.107 |

以行 22 的 46 秒/步为固定阈值，先满足阈值再最小化 GPU 数。四个诊断请求使用两种线程上限、各两个独立标签，采样 10 个不同标签序列。GPU-only 只看时延与 GPU，固定首选 1 GPU、线程档位 4 的 Offload+GC。当线程上限是 2 时，CPU-aware 和 Joint 的诊断投影先排除档位 4，Sequential 诊断投影顺序回退，三者都选 4 GPU、`221`。上限为 4 时，三者选 1 GPU、`zero-offload+gc`。2 和 4 是线程配置值，mCPU、Host RAM 和 GPU SKU 均为 UNKNOWN。三条记录只对指定查询生效；此处四种诊断模式比较同样的公开投影，并没有已认证的联合评分输入。160 次投影决策的完整部署判断均为 UNKNOWN。[原始决策与数据](../../../../experiments/hera/h2_2/results/rubick_cpu_projection.json)

## 实验 B 和 C · SYNTHETIC_FIXTURE

| 场景 | 策略 | 准入 | 完成 | 未完成 | 均值 JCT（模拟秒） | GPU 占用 | CPU 占用 | RAM 占用 | 碎片 | 轮耗时 p50 / p95（ms） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B 碎片 | GPUOnly | 100% | 3.2 | 0.8 | 6.217 | 32.5% | 17.2% | 13.7% | 0.589 | 0.81 / 1.96 |
| B 碎片 | Sequential | 100% | 3.2 | 0.8 | 6.217 | 32.5% | 17.2% | 13.7% | 0.589 | 0.79 / 1.97 |
| B 碎片 | HeraJoint | 100% | 3.7 | 0.3 | 6.037 | 35.3% | 20.0% | 16.1% | 0.432 | 3.51 / 13.28 |
| C 竞争 | GPUOnly | 94% | 3.9 | 1.1 | 6.178 | 52.2% | 30.2% | 25.2% | 0.642 | 1.99 / 6.81 |
| C 竞争 | Sequential | 98% | 4.1 | 0.9 | 5.995 | 54.0% | 30.8% | 25.7% | 0.653 | 1.51 / 5.80 |
| C 竞争 | HeraJoint | 100% | 4.2 | 0.8 | 5.920 | 55.4% | 32.2% | 26.9% | 0.639 | 7.08 / 32.60 |

合成候选的 UNKNOWN 率均为 0%。B 的 GPUOnly、Sequential、Joint 分别记录 167、167、97 条 `CAPACITY_EXCEEDED` 约束；C 为 602、517、517 条。同一候选可在多轮出现并触发多个约束。JSON 保存每项超限的 domain、需求和可用量，带宽、VRAM 和 NUMA 同样可追溯。表中时延来自本次本机执行。分数单位和模拟秒独立，表中 JCT 仅由合成完成事件产生。

B 第 0 个序列为 flex、gang、other、peer。GPUOnly 与 Sequential 将 flex 放到 `a-rich`，占用可用的双 A40 gang 中一张卡，gang 从 1 秒等到 9 秒，窗口内完成 3 个作业。Joint 将 flex 放到 `b-compact`，gang 在 1 秒立即启动且在 5 秒完成，窗口内完成 4 个。两种基线和 Joint 在第 8 个序列的放置与完成相同。C 第 0 个序列展示 NUMA RAM 导致的回退，明细见 [公平性对照](BASELINE_COMPARISON.md)。新增测试也单独验证 NUMA CPU 超限可以改变 A100 首选与最终选中的 SKU/Plan。

回放产物保存每个作业的候选资源和预测、所有轮次的排序与拒绝、被选配置、物理分配和租约、最终剩余资源、未运行/未完成作业及账本审计。实验 B 与 C 的差异只在所声明的合成模型和 10 个顺序内成立。[B 完整结果](../../../../experiments/hera/h2_2/results/fragmentation_synthetic.json) · [C 完整结果](../../../../experiments/hera/h2_2/results/competition_synthetic.json)
