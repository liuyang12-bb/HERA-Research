# HERA H2.6 真实画像回放

回放层使用 H2.5 `RealProfileAdapter`，读取 A 组单跑的 H2.5 兼容投影。适配器按 workload、plan、GPU configuration、placement 精确聚合，执行时间取重复 mean step time 的中位数。A 的实际 GPU 训练是 `MEASURED_TRAINING`。合计 30 个 optimizer step 的回放、逻辑到达时刻、资源预算与预留比例是 `MEASURED_PROFILE_SIMULATION`。在模拟中，三个作业同一逻辑时刻提交，两个输入排列用于检查队列顺序。该账本的一张 GPU 采用独占 GPU ID，因此三个作业串行取卡。C 的同 GPU 时间复用数据未进入这项回放，也未转成多机保证。

四种策略在同一条 trace 共享候选顺序、测得步时、候选搜索预算、虚拟节点预算和硬可行性检查。每个证据组各有 8 条回放输入，即四种预算乘两种到达排列。固定的单模型需求探针和 H2.3/H2.4 原策略权重随源代码保留。回放从提交运行至所有可运行作业结束、队列阻塞或 100 模拟秒上限。只有完整提交集合计平均 JCT、等待和 makespan。

| 证据组 | 提交给账本的证据 |
| --- | --- |
| `certified_only` | 原适配器的观察和 UNKNOWN。完整部署需求没有已验证上界 |
| `uncertified_empirical` | 绑定完全相同的 P95×1.25 观察估计，状态为 ESTIMATED，保持缺失上界与管理带宽要求 |
| `fixture_configured` | **SYNTHETIC_FIXTURE**。H2.5 离线代理将 CPU rate 配置转换成假定配额，将 commit 和 allocator 配置视作假定容量需求 |
| `fixture_empirical` | **SYNTHETIC_FIXTURE**。离线明确假定估计预约量是模拟的需求，使用原硬账本完成比较 |

配置代理的 rate 到 millicores 映射仅用于这组离线情景，未从原生百分比推断物理独占 CPU。两个 fixture 还明确假定该单设备作业无需管理链路预留。四组共用同一组已定义的模拟容量，便于把准入变化定位到需求证据。调度 wall-clock 时间独立记录，逻辑时钟未扣除该开销。

[固定矩阵](../../../../experiments/hera/h2_6/design.json) · [逐 trace 指标](../../../../experiments/hera/h2_6/results/replay/trace_metrics.csv) · [逐作业](../../../../experiments/hera/h2_6/results/replay/jobs.csv) · [准入审计](../../../../experiments/hera/h2_6/results/replay/admission.json) · [决策与账本事件](../../../../experiments/hera/h2_6/results/replay/decisions.jsonl.gz)

## 回放结果

两个严格证据组分别完成 32 次策略回放。所有提交均被硬准入阻塞，每次都保留三名作业的未完成记录，JCT 和 makespan 为 UNKNOWN。放行数为零说明本机画像缺少完整硬准入上界。P95×1.25 作为 `ESTIMATED` 进入同一检查时也没有通过。

下表是每个预算两条 trace 的均值。单元格列出平均 JCT / 平均等待 / 完整集合 makespan（模拟秒）。两种门控策略在所有样本都与 Sequential 持平，故与 Sequential 合列。数字表示成功完成三名作业的 trace，阻塞行三名均未完成。

| 离线证据假设 | 预算 | Sequential / Pressure-Gated / Opportunity-Aware | Static Cost |
| --- | --- | ---: | ---: |
| 配置代理 | 8,000m / 4,096 MiB | 14.351 / 7.176 / 21.527 | 14.698 / 7.349 / 22.047 |
| 配置代理 | 2,000m / 4,096 MiB | 20.581 / 10.290 / 30.871 | 20.581 / 10.290 / 30.871 |
| 配置代理 | 8,000m / 1,300 MiB | 阻塞 | 阻塞 |
| 配置代理 | 2,000m / 1,300 MiB | 阻塞 | 阻塞 |
| 经验预约 | 8,000m / 4,096 MiB | 14.351 / 7.176 / 21.527 | 14.351 / 7.176 / 21.527 |
| 经验预约 | 2,000m / 4,096 MiB | 31.441 / 15.721 / 47.162 | 31.441 / 15.721 / 47.162 |
| 经验预约 | 8,000m / 1,300 MiB | 14.351 / 7.176 / 21.527 | 14.351 / 7.176 / 21.527 |
| 经验预约 | 2,000m / 1,300 MiB | 31.441 / 15.721 / 47.162 | 31.441 / 15.721 / 47.162 |

- 在 ResNet18 → MobileNetV2 → ResNet18、配置代理与宽松预算下，Static Cost 对三名作业都选两线程 20% 计划。Sequential、Pressure-Gated 和 Opportunity-Aware 选 80% / 40% / 80%，后两名的模拟等待比 Static Cost 分别少 0.305 / 0.347 秒。两个到达排列中，这两种门控策略都缩短了相对 Static Cost 的 JCT；完整队列相对 Sequential 无收益。
- 两条 CPU 紧张 trace 都改变了可行配置。在 2,000m 下，配置代理仅放行 10% 的计划，选两线程；经验预约只放行部分无预取的观测配置。后一组的长等待来自候选限制与单 GPU 串行，说明观测 CPU 峰值和配置 cap 回答的是两种不同的问题。以经验估计通过模拟账本，无法推出同名 80% 计划占用 1.9 个物理核。
- 在 1,300 MiB 的 RAM 预算下，4,096 MiB 的 Job 配置代理拒绝全部候选，而 A 组实测 RSS 产生的模拟预约约 1,011–1,049 MiB，可以通过 RAM 检查。只有当实验显式采纳经验预约假设时才出现这项准入变化。
- 完成集合的 GPU 模拟预留率为 100%。表中配置代理的配额、经验组的样本估计及各自 CPU/RAM 预留率记在逐 trace CSV。所有策略使用同一 GPU 与节点，因此没有节点选择差异。每个 GPU ID 同时只接收一份 allocation；节省 RAM/CPU 无法把第二名作业移到可用 GPU 上，这决定了此处的收益范围。

[配对变化](../../../../experiments/hera/h2_6/results/replay/paired.csv) · [按策略汇总](../../../../experiments/hera/h2_6/results/replay/summary.json)

对 12 条完整轨迹的调度开销单独统计。Sequential、Static Cost、Pressure-Gated、Opportunity-Aware 的每条轨迹累计调度 wall-clock 中位数分别为 **5.58、23.28、23.26、22.20 ms**。这些是归档这一次运行的开销，重复回放检查计划、放置选择与非时钟指标相同，调度 wall-clock 波动单独保留。主结果没有相对 Sequential 的模拟 JCT 改善，也没有扣除这项开销后计算净收益。
