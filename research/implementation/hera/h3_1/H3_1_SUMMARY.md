# H3.1 共同画像与 Arena 准入对照

基于 `9a511b0717254e0755314778fdb33396367a0539`。修复了 DemandIndex 在空库存初始化时漏掉跨节点连通性校验的回归。已解析资源 claims 保持原语义，静态状态改由完整放置判定。两节点、各自合法但彼此不连通的链路回归明确得到 `UNKNOWN / GANG_NETWORK_UNVERIFIED`；增加连通域后得到 PASS。GPU 等价、显式绑定、覆盖截断和共享回退相关 H2.10 回归继续执行。

## A. 共同可表达菜单

| 条件 | 策略 | 平均 JCT (s) | 平均首次等待 (s) | Makespan (s) | 完成 | 双卡作业 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| roomy | HERA | 164.32 | 31.60 | 316.86 | 12/12 | 3 |
| roomy | Arena-Crius-admission | 143.45 | 60.19 | 310.83 | 12/12 | 12 |
| roomy | Rubick + 有界回退 | 143.45 | 60.19 | 310.83 | 12/12 | 12 |
| cpu-tight | HERA | 204.07 | 66.63 | 395.31 | 12/12 | 2 |
| cpu-tight | Arena-Crius-admission | 196.10 | 85.52 | 427.51 | 12/12 | 7 |
| cpu-tight | Rubick + 有界回退 | 196.10 | 85.52 | 427.51 | 12/12 | 7 |
| ram-tight | HERA | 204.07 | 66.63 | 395.31 | 12/12 | 2 |
| ram-tight | Arena-Crius-admission | 196.10 | 85.52 | 427.51 | 12/12 | 7 |
| ram-tight | Rubick + 有界回退 | 196.10 | 85.52 | 427.51 | 12/12 | 7 |

Arena 与 Rubick 在这三个条件下的 12 条逐作业分配和时间记录完全一致。HERA 在三组缩短首次等待，同时平均 JCT 更长。紧张两组的 HERA makespan 更短，roomy 则略长。

## B. 各系统当前支持的完整菜单

| 条件 | 策略 | 平均 JCT (s) | 平均首次等待 (s) | Makespan (s) | 完成 | 双卡作业 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| roomy | HERA | 164.32 | 31.60 | 316.86 | 12/12 | 3 |
| cpu-tight | HERA | 193.39 | 37.46 | 388.23 | 12/12 | 2 |
| ram-tight | HERA | 193.39 | 37.46 | 388.23 | 12/12 | 2 |

HERA 完整视图多了两类合成单卡 lean。roomy 未接受 lean，结果持平。CPU-tight 和 RAM-tight 分别接受 6 次 lean，两组均缩短了 HERA 自己的首次等待和平均 JCT。Arena 与 Rubick 的完整能力仍是共同投影的四个计划，直接复用 A 组这六个结果。这张表与 A 组使用不同的 HERA 计划菜单，分开解读。

## 解释与计量

- **roomy 的 GPU 数量选择。** j03（Wide ResNet）在 n3 由 HERA 选单卡，0 s 开始、207.07 s 完成。两套基线为同一作业选双卡，117.90 s 完成。HERA 留出的卡使 j04 在 20 s 启动，两套基线的 j04 在 62.92 s 启动。较短等待被一些作业更慢的单卡步时抵消，本组平均 JCT 为 164.32 s 对 143.45 s。[HERA roomy](results/common--roomy--hera.json) · [Arena roomy](results/common--roomy--arena.json)
- **紧张组的硬门与原生提案。** CPU-tight 的 j02 在 n2 被 Arena 原生提案选作双卡，需 5,000m，高于该节点的 4,000m。RAM-tight 对同一作业的双卡方案要求 14 GiB，高于 n2 的 12 GiB。两次均由共享准入拒绝，然后接受另一条原生单卡提案。每个紧张组的 Arena 记录 51 次对应 host 约束失败，涉及重复提案，恰有 5 个作业接受较低收益的另一条原生提案。Rubick 两组各执行 188 次回退检查，成功 5 次。它与 Arena 恰好产生了相同的实际结果，原生请求过程和内部排序仍各自独立。[CPU-tight Arena 决策](results/common--cpu-tight--arena.json) · [RAM-tight Rubick 回退](results/common--ram-tight--rubick-fallback.json)
- **紧张组的队列结果。** 共同菜单中 HERA 在 69.91 s 把 j04、j05 都以单卡放进 n0，基线此时把 n0 的两张卡给 j04。HERA 的 j04 更晚完成，但 j05 提早启动。HERA 平均 JCT 为 204.07 s，基线为 196.10 s，HERA 的 makespan 缩短 32.19 s。CPU-tight 与 RAM-tight 的结果相同，因为这份合同中两种紧张资源都排除了 n2/n3 上的公开双卡配置。进入完整菜单后，j02、j03 可以在 n2 同驻合成 lean，j04、j05 则都在 20 s 以 lean 启动。这是菜单能力对照。[共同 HERA](results/common--cpu-tight--hera.json) · [完整菜单 HERA](results/full--cpu-tight--hera.json)

VRAM 未形成硬门拒绝。HERA 候选前筛已排除了这些案例中的拥挤节点，逐例记录 31／23／23 次硬门候选评估。完整菜单为 49／39／39 次。Arena 三组各记录 116 次官方形状搜索。Rubick 原生调用及回退计数以逐例摘要为准。调度外层和原生／回退子阶段各自列示，子阶段不再累计进外层。旁路诊断耗时为零。写盘单独测量，其中 Arena 初始化包含冷进程加载官方模块与数据库。计时只反映本地这次小回放。

| 共同回放 | 初始化 (ms) | 调度外层 (ms) | 原生子阶段 (ms) | Rubick 回退子阶段 (ms) | 写盘 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| roomy · HERA | 18.75 | 22.16 | — | — | 12.00 |
| roomy · Arena-Crius-admission | 1331.92 | 53.79 | 45.09 | — | 6.40 |
| roomy · Rubick + 有界回退 | 17.82 | 47.20 | 30.15 | 1.47 | 14.58 |
| cpu-tight · HERA | 16.29 | 16.50 | — | — | 3.07 |
| cpu-tight · Arena-Crius-admission | 1255.50 | 73.79 | 52.80 | — | 7.12 |
| cpu-tight · Rubick + 有界回退 | 18.76 | 71.63 | 30.88 | 25.44 | 5.93 |
| ram-tight · HERA | 17.66 | 15.86 | — | — | 2.59 |
| ram-tight · Arena-Crius-admission | 1255.37 | 72.58 | 52.24 | — | 6.93 |
| ram-tight · Rubick + 有界回退 | 19.29 | 68.45 | 32.58 | 20.59 | 5.72 |

所有数据属于使用公开 GPU 步时与合成资源合同的 CPU-only 模拟回放，lean 值仅是合成估计。GPU SKU、节点容量、工作量、同刻事件顺序和非抢占协议在每组共享。原档案、Gavel 时间口径和 HERA 评分权重均按 H2.10 基线。仅一条固定 trace，诊断默认 off。

## 验证

- **204 项 CPU-only 测试通过，1 项跳过。** 跳过的是 opt-in 的千作业压力测试。上游 Arena 在 Python 3.13 下产生一项既有字符串转义警告，未影响调用。
- 两节点连通／不连通、视图外拒绝、同计划步时与工作量解释、官方 Arena 调用、硬拒绝后的账本和训练进度、以及预算耗尽后的有界重试均做定向验证。
- 13 个实际回放各完成并释放了全部 12 个作业。另有 6 个完整菜单结果直接引用同输入、同能力的 A 组结果。默认 bounded smoke 评估 31 个候选并完成，实际未触发墙钟截断；可控时钟测试覆盖恢复和达到重试上限两条分支。
- 逐例核对了共同画像散列、每作业资源与画像对应、预留积分及最终账本归零。无受阻验证。

## 补齐 Arena 完整执行路径所需接口

1. **运行中状态与动作提案接口。** 把真实已接受的节点、GPU、已执行步数、上轮 AP 配置及等待状态映射为可读状态，并将官方运行中升级、缩放、迁移的提案从 `schedule()` 的固定时间推进中拆出来。
2. **可提交的执行计划与性能查询。** 补齐具体阶段、PP/DP/TP、microbatch、原始精度及设备拓扑。为每个计划和实际放置提供可核验的 CPU/RAM/VRAM 与链路需求。
3. **重配置事务及运行时确认。** 给暂停、checkpoint、状态搬运、恢复、缩放和 GPU 迁移安排带成本的事件，处理旧／新 lease 联合预留、失败回滚和数据状态确认。将暂停、运行、被抢占及完成时间与共同事件时钟联动。

## 复现

在已配置 H2.9.2 CPU 依赖及固定 Arena、Rubick 子模块的仓库根目录运行。Windows 首次检出 Rubick 需要参照该阶段的稀疏检出说明。[依赖与 Windows 检出](../h2_9_2/H2_9_2_SUMMARY.md)

```powershell
python -B -m experiments.hera.h3_1.run --out "$env:TEMP\hera-h3-1"
$env:HERA_H28_LARGE_TESTS = '0'
python -B -m pytest -q -p no:cacheprovider tests/hera
```

[画像来源](PROFILE_PROVENANCE.md) · [基线能力](BASELINE_CAPABILITIES.md) · [逐轮和逐作业原始归档](results/)
