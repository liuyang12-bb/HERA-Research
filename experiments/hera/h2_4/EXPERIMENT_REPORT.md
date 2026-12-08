# HERA H2.4 实验报告

H2.4 对原 H2.3 的 40 条合成 trace 做四策略完整集合回放，并在 RTX 3060 Laptop GPU 上采集两套独立真实训练画像。两种新策略在这批 trace 上产生相同的逐作业选择和时间，均解决了宽松组相对静态方案的 JCT 退化，也保持了竞争组收益。真实画像包含 39 条有效记录，按实验范围和实际运行环境单独归档。

## 评分与公平性

对照使用 Sequential、Static Cost（原 HeraJoint）、Pressure-Gated 和 Opportunity-Aware。冻结规则先于回放提交。Pressure-Gated 用剩余 GPU 数、节点 host 余量与当前可行需求的上界判断 CPU/RAM 是否应定价；Opportunity-Aware 用 H2.1 私有账本试放并检查已提交作业与固定探针的摆法，只给可归因于 CPU/RAM 的可行性损失增加该资源的边际费用。两者继承原 CPU 0.15、RAM 0.20、带宽 0.05、全资源探针 0.75 的配置，并将候选预计服务时间额外开销限制为一个 4 秒评分窗口。

逐条比对 H2.3 已提交的输入 manifest，覆盖 workload、搜索预算、GPU 配置、候选原始资源和时间、容量、提交时刻与次序。Sequential 与 Static Cost 的完整逐作业结果也与 H2.3 档案一致。H2.1 硬资源检查和准入保持同一代码路径，包括 UNKNOWN 检查和试预留；分数只参与 PASS 候选排序。机会计算使用当轮已提交作业和事先固定的探针，候选不依赖未来 trace 结果。 [冻结设计](ALGORITHM_DESIGN.md) · [冻结参数](design.json) · [H2.3 输入](../h2_3/results/inputs.jsonl.gz)

## 合成回放 · SYNTHETIC_FIXTURE

每组 10 条配对 trace，四策略共 160 次运行。原 H2.3 的 100 模拟秒 drain 安全上限仍适用，所有 cohort 完整结束。表格单位为模拟秒，各列按相同 trace 平均，依次给出平均 JCT、平均等待、整批 makespan。两种新策略逐作业完全吻合，合列显示。

| 条件 | Sequential | Static Cost | Pressure-Gated / Opportunity-Aware |
| --- | --- | --- | --- |
| 宽松 | 3.74750 / 0.39000 / 8.250 | 3.83750 / 0.42000 / 8.450 | **3.74750 / 0.39000 / 8.250** |
| CPU 紧张 | 4.78750 / 1.04500 / 10.650 | 4.64875 / 0.74625 / 10.050 | **4.63875 / 0.74625 / 10.050** |
| RAM 紧张 | 4.38250 / 1.34250 / 9.025 | 4.05625 / 0.71125 / 8.125 | **4.03125 / 0.69875 / 8.075** |
| 混合竞争 | 4.38250 / 1.16125 / 10.050 | 4.19750 / 0.74125 / 9.500 | **4.10500 / 0.70625 / 9.300** |

| 条件 | JCT 对 Static 改善/持平/退化 | 等待对 Static | makespan 对 Static | JCT 对 Sequential |
| --- | ---: | ---: | ---: | ---: |
| 宽松 | 4/6/0 | 2/8/0 | 2/8/0 | 0/10/0 |
| CPU 紧张 | 1/9/0 | 0/10/0 | 0/10/0 | 4/3/3 |
| RAM 紧张 | 1/9/0 | 1/9/0 | 1/9/0 | 7/2/1 |
| 混合竞争 | 3/7/0 | 2/8/0 | 2/8/0 | 4/5/1 |

- `loose-09` 中两个 CPU 作业只剩一步，Static 的进度项打平，选了 2.25 秒的 Light。两种新策略看到 CPU 节省没有给同域其它需求释放额外机会，选回 1.75 秒 Fast。第二个 peer 从 2.25 秒提前至 1.75 秒启动，平均 JCT 从 4.40 回到 4.00，makespan 从 8.50 回到 7.50。
- `mixed-01` 中保留经济型计划使第二个 RAM 作业从 5.25 秒提前至 0.50 秒启动。相对 Sequential，两种新策略的 makespan 仍从 14.50 降至 11.25。相比 Static，三个竞争组任一已公布完整集合指标均无逐 trace 回退。
- `ram_tight-01` 等相对 Sequential 的退化照常保留。此例两个较早的前景作业已经占满两张卡；省下 RAM 仍给不出第三张卡。慢计划把后来的 peer 从 3.50 推迟到 4.50 秒。固定探针对改变局部资源余量敏感，实际队列和探针的需求排序可能不同。
- 当前消融范围内，Opportunity-Aware 提供了可归因解释，尚未观察到比 Pressure-Gated 更好的决策结果。多个备选、新的拓扑、探针分布偏差和估计误差会改变信号，40 条有限验证无法证明两者一般等价。

### 预留占用与运行开销

单元格为 GPU 槽位、CPU quota、Host RAM 的 drain 时间加权预留占用百分比。这里的 GPU 比例用于调度资源记账。

| 条件 | Sequential | Static Cost | Pressure-Gated 与 Opportunity-Aware |
| --- | --- | --- | --- |
| 宽松 | 31.82 / 17.90 / 13.99 | 31.59 / 16.16 / 13.24 | 31.82 / 17.90 / 13.99 |
| CPU 紧张 | 27.29 / 14.71 / 8.20 | 30.53 / 12.96 / 7.80 | 30.46 / 13.13 / 7.90 |
| RAM 紧张 | 25.39 / 10.03 / 13.70 | 30.39 / 10.15 / 10.49 | 30.61 / 10.78 / 11.03 |
| 混合竞争 | 24.85 / 13.55 / 10.63 | 27.65 / 11.08 / 8.63 | 27.88 / 12.68 / 9.76 |

宽松组平均每条 trace 的调度 wall-clock 分别为 **5.56、19.52、20.42、19.82 ms**。候选生成和完整 replay 附加耗时单列，逻辑时钟未扣除这些时间。资源占用稍高与作业更快完成可以同时发生。需求阻塞指标为固定探针的时间加权阻塞比例。原始日志含每个作业、每轮候选的硬检查、排序及打分；新策略还带机会来源、价格乘数和服务时间上界。 [逐 trace](results/replay/trace_metrics.csv) · [逐作业](results/replay/jobs.csv) · [配对方向](results/replay/paired.csv) · [决策日志](results/replay/decisions.jsonl.gz)

## 真实画像 · MEASURED_TRAINING

使用同一 RTX 3060 Laptop GPU，固定 global batch 64。主矩阵 9 个单跑配置、各三次，共 27 条；另有三次真实并发，每次两个过程，共 6 条。计算侧补充有两种 microbatch 各三次，再采 6 条。**39 条全部通过 Schema、来源分类、准确 binding 与运行代码摘要检查**。并发使用同一物理设备的时间复用。表内以每个重复的稳态步均值取中位数，P95、最小、最大和所有逐步数据在原始档案中。

| 对照 | 观测 |
| --- | --- |
| CPU hard cap 10% / 40%，2 个 loader workers | 160.93 / 162.16 ms 每步；三次小样本未显示增加此配额带来加速。40% 同工作负载的 0 worker 配置为 136.50 ms。 |
| Host RAM 2 / 4 GiB commit cap | 2.411 / 2.349 ms 每步，进程树 RSS 峰值的重复中位数均约 466 MB，job commit 峰值约 1.55 GB，两个 cap 都未触发明显压力。 |
| Pageable / pinned，同一 H2D workload | H2D CUDA event 区间 2.556 / 1.274 ms 每步，整体 59.40 / 58.87 ms。Pinned 微批显式缓冲量为 6,422,656 bytes。 |
| 同设备并发组合 | Loader-high 的 20 步稳态墙钟从 3.255 到 3.111 秒，Compute-micro32 从 1.132 到 1.366 秒。匹配重复的串行时间和中位数 4.357 秒，并发 makespan 中位数 3.114 秒。 |
| 预缓存 microbatch 32 / 16，batch 64 | 8.754 / 13.830 ms 每步，GPU 训练 stream 区间 6.091 / 11.053 ms，CuPy 已用 VRAM 峰值约 12.45 / 9.23 MB。这是一对在指定设备上实际运行的快/省显存方案。 |

Windows 下的 throttling 次数、时长、NUMA 内存分布和 pinned memory 总量无可信读数，持续标为 UNKNOWN。GPU 利用率是设备级采样；WDDM 和短窗口粒度限制了 per-job 解释。单台设备的 MNIST 标定无法给任意 workload 指定认证资源边界。实测记录未加入 H2.3 的合成候选集。 [真实采集步骤与限制](calibration/MEASUREMENT.md) · [主矩阵汇总](results/calibration/summary.json) · [计算侧补充汇总](results/compute-focused/summary.json)

## 复现与审核

CPU-only 测试共 **128 项**，含原 115 项与 13 项新增。合成回放复跑校验逐 trace/作业输出，仅 wall-clock 测时随运行变化。GPU 上独立验证了两个积累微批的数值梯度与交叉熵，以及全量原始画像与代码提交的绑定。正式采集命令见 [真实测量说明](calibration/MEASUREMENT.md)。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -v
python -B -X utf8 -m experiments.hera.h2_4.run_replay --out experiments/hera/h2_4/results/replay-local
```
