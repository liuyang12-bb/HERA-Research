# H2.10 小规模共同回放

四节点八张模拟 GPU，12 个作业。roomy、CPU-tight、RAM-tight 复用 H2.9.2 冻结输入。Rubick 原路径和增强路径共用官方 `MorphlingPolicy.optimize()`。增强路径在整批原提案确认完毕后，先按原提案顺序处理被拒作业，再按到达顺序处理无提案作业。优先检查原计划换节点，再检查可见的 fast 单卡计划。全部走同一个逐节点硬门，接受第一个 PASS。单卡、双卡两档来自原投影。只有实际获得 lease 的作业进入官方下一轮有效分配。[生效输入](results/effective_config.json) · [回退程序](../../../../adapters/rubick_fallback.py)

## 完整提交集合

| 条件 | 策略 | 提交/完成 | 平均 JCT (s) | 首次等待 (s) | Makespan (s) | 双卡作业 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| roomy | HERA 全目录 | 12/12 | 112.92 | 39.54 | 173.50 | 3 |
| roomy | Rubick 原适配 | 12/12 | 135.67 | 68.17 | 227.50 | 12 |
| roomy | Rubick 有界回退 | 12/12 | 135.67 | 68.17 | 227.50 | 12 |
| cpu-tight | HERA 全目录 | 12/12 | 121.75 | 42.38 | 185.00 | 2 |
| cpu-tight | Rubick 原适配 | 12/12 | 242.58 | 175.08 | 432.50 | 12 |
| cpu-tight | Rubick 有界回退 | 12/12 | 143.71 | 72.75 | 234.50 | 7 |
| cpu-tight | HERA fast/wide | 12/12 | 143.71 | 72.75 | 234.50 | 7 |
| ram-tight | HERA 全目录 | 12/12 | 117.79 | 40.25 | 175.50 | 3 |
| ram-tight | Rubick 原适配 | 12/12 | 157.50 | 90.00 | 286.00 | 12 |
| ram-tight | Rubick 有界回退 | 12/12 | 139.71 | 70.08 | 234.00 | 9 |
| ram-tight | HERA fast/wide | 12/12 | 141.83 | 70.21 | 236.50 | 6 |

所有主对照与控制都启动并完成 12 个作业，GPU、CPU、RAM 和其余账本条目全部释放。等待时间为提交到首次启动。整批 JCT 与 makespan 只在全部完成时计算。资源积分是 GPU-slot·s、millicore·s 和 byte·s，在逐例 JSON 中保留原值和容量时间占比。

## 决策解释

- **等价探针改变了首批后的放置空间。** roomy 的 j00–j02 仍在 n0–n2 选择双卡。j03 从 n3 的 `ram-wide` 改为 `ram-fast`。此时 n3 还留一张卡，j04 用 `cpu-fast` 在 5 s 启动。旧代表卡探针让单卡和双卡产生相同的 1.0 阻断费用，旧回放的 j04 到 63 s 才启动。原代价修正后，roomy 只剩三个双卡作业。CPU-tight 相比 H2.9.2 的 HERA mean JCT 122.33 → 121.75 s，makespan 182.0 → 185.0 s，尾部指标有退化。[旧基线](results/before_fix_probe_reproduction.json) · [新 roomy](results/hera-roomy.json)
- **CPU 紧张回退。** 增强 Rubick 在 0 s 为 n2 上被拒的 j02 换用可行的 `cpu-fast` 选项，把 n3 上的 j03 降为 `ram-fast`。原提案每台需 4,000m，已接受的单卡方案进入下一轮实际分配。增强后相对全目录 HERA 仍多 21.96 s mean JCT、49.5 s makespan。同 fast/wide 菜单的 HERA 与增强 Rubick 的所有作业配置、放置和时间一致。[Rubick 回退](results/rubick-fallback-cpu-tight.json) · [HERA 同菜单](results/hera-fast-wide-cpu-tight.json)
- **RAM 紧张回退。** n3 的 j03 双卡要 14 GiB，12 GiB 容量拒绝它。回退以 12 GiB 的 `ram-fast` 运行。相对全目录 HERA，增强后仍多 21.92 s mean JCT、58.5 s makespan。同菜单对照中，HERA 给 j04 和 j10 选单卡，增强 Rubick 选双卡。HERA 的 j09 在 127 s 启动，增强 Rubick 在 119 s 启动。增强 Rubick 的整批完成时间比 HERA 同菜单短 2.5 s。[Rubick 回退](results/rubick-fallback-ram-tight.json) · [HERA 同菜单](results/hera-fast-wide-ram-tight.json)

| 条件 | 原提案硬门拒绝 | 回退检查 / 接受 | 回退 GPU 槽位拒绝 | 回退硬门拒绝 | 触及轮计数上限 |
| --- | --- | ---: | ---: | ---: | ---: |
| roomy | 0 | 160 / 0 | 160 | 0 | 2 |
| cpu-tight | CPU 5 | 188 / 5 | 98 | 85 | 3 |
| ram-tight | HOST_RAM 3 | 172 / 3 | 126 | 43 | 2 |

回退检查数是跨轮总量。roomy 的 160 次额外检查均遇到 GPU 槽位不足，最终结果与原适配持平。本次没有触发回退墙钟截断。定向测试用可控时钟分别触发时间、每作业和每轮计数上限。回退也存在测量到的额外开销，见逐例子阶段。

## 诊断、预算与计时

| CPU-tight 观察 | 旁路条目 | 初始化 (ms) | 调度核心 (ms) | 诊断 (ms) | 端到端 (ms) | 写盘 (ms) | 文件大小 (字节) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hera-cpu-tight | 0 | 13.09 | 17.26 | 0.00 | 32.35 | 1.99 | 66,452 |
| hera-cpu-tight-sampled | 48 | 12.95 | 17.77 | 3.33 | 36.27 | 2.96 | 76,878 |
| hera-cpu-tight-full | 768 | 12.06 | 18.21 | 30.89 | 63.71 | 3.80 | 219,658 |
| rubick-cpu-tight | 0 | 3.95 | 55.76 | 0.00 | 61.77 | 2.71 | 129,781 |
| rubick-cpu-tight-full | 1704 | 3.53 | 50.98 | 174.54 | 231.22 | 9.80 | 448,258 |
| rubick-fallback-cpu-tight | 0 | 4.79 | 62.60 | 0.00 | 69.28 | 4.13 | 227,836 |
| rubick-fallback-cpu-tight-full | 1248 | 4.60 | 68.09 | 84.34 | 159.34 | 8.76 | 472,715 |

主场景 HERA 候选评估量依次为 roomy 49、CPU-tight 37、RAM-tight 44。fast/wide 控制分别评估 26 和 30。实际 bounded smoke 评估 49 个候选并排空，未触发墙钟截断。逐轮日志保留完整性、裁剪与预算标签；GPU 等价裁剪标签描述具体身份枚举，并非需求探针误报已阻断。

生产对照的 off 模式未调用 `probe_pending`。sampled 每个观察点最多检查 12 个等待作业的采样来源，抽取最多 2 个作业，每作业最多 4 个计划／节点组合，每次回放最多 48 条。full 仅用显式 `--verify-diagnostics` 在一个四节点小场景生成对照。关闭旁路诊断后，硬准入、提交、释放及最终账本验证仍运行。初始化与最终账本审计可以触及整个库存；调度过程中资源积分用已接受 lease 的增量维护。候选级需求检查用受影响索引与原预算，完整枚举只出现在独立参照。

时间为 CPU-only 墙钟测量。回退是调度核心的子阶段，诊断及日志写出分开计量，写出包含 JSON 序列化和落盘。初始化和诊断均计入端到端回放，写盘在端到端回放之后。只报告本机单次运行，不把设置值或这个规模的耗时外推为最坏延迟或规模保证。[各例机器可读指标](results/metrics.json) · [记录大小及写盘计时](results/logs_manifest.json)
