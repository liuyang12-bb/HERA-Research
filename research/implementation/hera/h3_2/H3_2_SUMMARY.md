# HERA H3.2 有界的完成时间目标对齐

完成时间模式在 4 个共同菜单场景中，相对 HERA H3.1 legacy，平均 JCT 改善 2 场、持平 2 场。两场改善都伴随 P95 JCT 和 makespan 增长。Rubick 有界回退和 Arena-Crius-admission 在四场的平均 JCT 均低于完成时间模式。扩展菜单的 CPU 紧张对照中，新模式的平均 JCT 高 9.67 秒。

## 共同菜单

4 节点各 2 卡，每场 12 作业。所有策略使用相同的 H3.1 公开 V100 步时和合成 CPU、Host RAM、VRAM 合同。新执行 21 场，包含 4 场消融、14 场共同菜单对照、2 场扩展菜单对照及 1 场默认 bounded smoke。另复用原 roomy 和 cpu-tight 的两场 Arena 归档，23 场均完成 12 个作业并清空账本。所有完成集合均核对平均 JCT 等于平均首次等待加平均执行时间，浮点误差低于 10⁻¹⁰ 秒。

| 场景 | 策略 | 平均 JCT（秒） | 平均等待（秒） | 平均执行（秒） | Makespan（秒） | P95 JCT（秒） | 单卡 / 双卡 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| roomy | HERA legacy | 164.32 | 31.60 | 132.72 | 316.86 | 256.86 | 9 / 3 |
| roomy | HERA 完成时间 | 161.95 | 42.44 | 119.51 | 357.50 | 297.50 | 7 / 5 |
| roomy | Rubick / Arena | 143.45 | 60.19 | 83.26 | 310.83 | 250.83 | 0 / 12 |
| cpu-tight | HERA legacy | 204.07 | 66.63 | 137.44 | 395.31 | 335.31 | 10 / 2 |
| cpu-tight | HERA 完成时间 | 204.07 | 66.63 | 137.44 | 395.31 | 335.31 | 10 / 2 |
| cpu-tight | Rubick / Arena | 196.10 | 85.52 | 110.58 | 427.51 | 367.51 | 5 / 7 |
| host-split | HERA legacy | 178.41 | 62.05 | 116.36 | 376.49 | 331.49 | 6 / 6 |
| host-split | HERA 完成时间 | 178.41 | 62.05 | 116.36 | 376.49 | 331.49 | 6 / 6 |
| host-split | Rubick / Arena | 164.96 | 68.86 | 96.10 | 321.55 | 261.55 | 2 / 10 |
| reverse-batches | HERA legacy | 170.69 | 40.15 | 130.54 | 316.86 | 256.86 | 9 / 3 |
| reverse-batches | HERA 完成时间 | 161.56 | 43.03 | 118.53 | 322.46 | 262.46 | 7 / 5 |
| reverse-batches | Rubick / Arena | 146.52 | 63.25 | 83.26 | 288.00 | 228.00 | 0 / 12 |

P95 用最近秩定义，在 12 作业场景等于最大 JCT。Rubick 指官方 MorphlingPolicy 加外部有界回退，Arena 指 H3.1 的 Arena-Crius-admission，范围是初始放置。表中两者逐作业结果一致，调度开销和拒绝记录分别归档。全部时间结果来自公开步时驱动的 CPU 模拟。 [汇总数据](results/summary.json) · [基线能力](../h3_1/BASELINE_CAPABILITIES.md) · [画像来源](../h3_1/PROFILE_PROVENANCE.md)

roomy 的 j03 在 0 秒从 n3 单卡改选双卡，完成由 207.07 秒提前到 117.90 秒。j04 在 20 秒到达，开始时间由 20.00 推迟到 62.92 秒，完成由 126.34 推迟到 169.26 秒。j04 在新状态中的影子比较触及 112 次检查上限，沿用已通过硬门的 legacy 单卡。队尾 j11 推迟 40.64 秒，形成该场 P95 和 makespan 差异。批内反转后首批末位变成 j00，它也从单卡改用双卡。该场平均 JCT 下降 9.13 秒，尾部与 makespan 增加 5.60 秒。

cpu-tight 仍在 n2、n3 的 4000m CPU 条件下以单卡启动 j02、j03、j06 等作业，并在资源充足的节点选双卡。该场有两次比较触及影子检查上限，host-split 有三次。两场逐作业决策与 legacy 相同。 [逐作业与决策记录](results)

## 两个冻结输入

host-split 沿用原工作量和到达。n0 为 6000m/32 GiB，n1 为 7500m/20 GiB，n2 为 6500m/14 GiB，n3 为 5000m/24 GiB。下表在运行策略前使用同一硬门核验，B 为 BERT，W 为 Wide ResNet。两项相加表示同节点双作业共置。

| 节点 | B 单卡 | B 双卡 | W 单卡 | W 双卡 | B 单卡 + B 单卡 | B 单卡 + W 单卡 | W 单卡 + W 单卡 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| n0 | 通过 | 通过 | 通过 | 通过 | 通过 | CPU | CPU |
| n1 | 通过 | 通过 | 通过 | 通过 | 通过 | Host RAM | Host RAM |
| n2 | 通过 | 通过 | 通过 | Host RAM | Host RAM | Host RAM | CPU 和 Host RAM |
| n3 | 通过 | 通过 | 通过 | CPU | CPU | CPU | CPU |

reverse-batches 使用 roomy 容量，在每个同一到达时刻内反转顺序，逐 Job ID 保留模型、步数和合同。两项输入均在实现新比较目标前冻结。 [冻结参数](../../../../experiments/hera/h3_2/frozen.json) · [准入表和约束原因](results/frozen_host_feasibility.json)

## 扩展菜单和 bounded smoke

| 场景 | 策略 | 平均 JCT（秒） | 平均等待（秒） | 平均执行（秒） | Makespan（秒） | P95 JCT（秒） | 单卡 / 双卡（其中 lean） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full cpu-tight | HERA legacy | 193.39 | 37.46 | 155.93 | 388.23 | 328.23 | 10 / 2（6） |
| full cpu-tight | HERA 完成时间 | 203.06 | 59.34 | 143.72 | 377.79 | 317.79 | 10 / 2（2） |
| bounded roomy | HERA 完成时间 | 161.95 | 42.44 | 119.51 | 357.50 | 297.50 | 7 / 5（0） |

两个 lean 是 H3.1 已定义的合成方案，只进入 full 菜单。新模式在 full cpu-tight 少用四次 lean，执行减少 12.21 秒，等待增加 21.88 秒，平均 JCT 增加 9.67 秒，makespan 缩短 10.43 秒。

## 预算与调度开销

共同菜单主对照使用确定性计数预算。影子与主候选检查扣减同一个作业和轮次计数。表中调度外层包含影子及其他子阶段。初始化和写盘分别计时。H3.2 也记录了查询、放置枚举、硬门、探针与排序子阶段，以及 Rubick 和 Arena 的原生子调用。

| 场景 | 主检查 legacy / 新 | 影子检查 / 预测事件 | 新模式安全回退 | 外层 legacy / 新（ms） | 影子 / 初始化 / 写盘（ms） |
| --- | ---: | ---: | --- | ---: | ---: |
| roomy | 31 / 32 | 454 / 3 | 3 次影子检查上限 | 22.09 / 57.88 | 35.33 / 22.20 / 3.13 |
| cpu-tight | 23 / 23 | 300 / 1 | 2 次影子检查上限 | 18.17 / 41.71 | 27.52 / 14.65 / 3.29 |
| host-split | 29 / 29 | 396 / 2 | 3 次影子检查上限 | 20.77 / 60.25 | 39.53 / 18.61 / 3.07 |
| reverse-batches | 31 / 32 | 459 / 3 | 3 次影子检查上限 | 20.13 / 59.59 | 35.66 / 18.40 / 3.41 |
| full cpu-tight | 39 / 40 | 684 / 10 | 4 次影子检查上限 | 26.77 / 79.12 | 50.81 / 24.24 / 3.02 |
| bounded roomy | — / 32 | 188 / 1 | 4 次作业时间预算 | — / 39.74 | 15.79 / 19.52 / 4.45 |

bounded 使用默认 5 ms/作业、100 ms/轮，按协作式检查点运行，本次最大单轮外层耗时 13.25 ms。调度 wall-clock 独立于模拟时钟。复用的 Arena 两场计时来自 H3.1 归档。 [计时与预算分类](results/summary.json)

Rubick 重试修复后重新执行原两场。roomy 回退检查由 172 变为 144，新增一次正延迟重试。cpu-tight 由 188 变为 164，新增两次。两场的接受计划、节点及开始和完成时间与原始归档逐作业一致。 [历史对照核验](results/verification.json)

## 复现

在具备 H3.1 CPU 依赖和固定子模块的工作树执行。

```powershell
python -B -m experiments.hera.h3_2.run --out "$env:TEMP\hera-h3-2"
$env:HERA_H28_LARGE_TESTS='0'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
python -B -m pytest -q tests -p no:cacheprovider
```

CPU-only 测试 212 通过、1 跳过。跳过的是大型压力用例，唯一警告来自 Arena 固定版本的 Python 3.13 转义序列。H3.2 覆盖单作业、强弱双卡加速、CPU/RAM 硬门、预算回退、未知等待作业及 Rubick 单作业重试。 [测试日志](results/TEST_RUN.log) · [生效配置](results/effective_config.json) · [SHA256 清单](results/SHA256SUMS.txt)

下一项优先工作是复用影子试算中已知的放置可行性结果，减少同一释放前的重复检查，并在相同冻结输入上观察回退率和尾部 JCT。
