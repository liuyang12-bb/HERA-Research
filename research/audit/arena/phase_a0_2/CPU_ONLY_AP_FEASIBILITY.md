# CPU-only AP 可行性

复跑环境为现有 CPython 3.13.9 CPU 环境。画像脚本只使用标准库，查询兼容性探针另使用既有 NumPy 依赖加载 Arena 的 CPU `DatabaseQuerier`。统计、查询及探针均读取固定 checkout。原始配置和两个运行日志保存在 `experiments/arena/a0_2/`。[查询配置](AP_QUERY_CONFIG.json) · [候选表](AP_CANDIDATES.csv) · [查询结果](AP_QUERY_RESULTS.json) · [上游探针](UPSTREAM_QUERY_PROBE.json)

运行下面两条命令前，在仓库根初始化第一级 `upstream/arena` 子模块到记录的提交。Windows Conda 环境在运行上游探针前需要激活以使 NumPy 的动态库可用。

```powershell
python -I -B -X utf8 scripts/phase_a0_2/query_ap_profiles.py --arena upstream/arena --config research/audit/arena/phase_a0_2/AP_QUERY_CONFIG.json --out experiments/arena/a0_2
python -I -B -X utf8 scripts/phase_a0_2/verify_upstream_query.py --arena upstream/arena --out experiments/arena/a0_2
```

## 样本选择与结果

以有限正值的不同 `(原始设备键, PP, DP, MP)` 数排序。每个家族/规模先取覆盖最高的 batch，再取前三个规模。键数相同按模型键字典序。三项均为全局 batch 512。

| 模型 | 归并后有效键 | 无冲突候选 |
| --- | ---: | ---: |
| Wide ResNet 2B | 99 | 96 |
| MoE 2.4B | 95 | 81 |
| Wide ResNet 1B | 93 | 90 |
| 共计 | 287 | 267 |

20 个重复键、40 条相互冲突记录保存在查询结果，候选表排除这 20 个键。不为并行度冲突选择最快行或均值，不对缺失做迁移、插值或扩张。

| 固定模型 | 精确 GPU 布局 | (PP, DP, MP) | s/iter | samples/s |
| --- | --- | --- | ---: | ---: |
| Wide ResNet 2B | A40，4 节点 × 2 | (2,2,2) | 26.85 | 19.07 |
| Wide ResNet 1B | A10，2 × 2 | (2,2,1) | 28.38 | 18.04 |
| Wide ResNet 1B | A40，2 × 2 | (2,2,1) | 22.56 | 22.70 |
| Wide ResNet 1B | A100，2 × 2 | (2,2,1) | 17.01 | 30.10 |
| MoE 2.4B | A100，1 × 4 | (1,4,1) | 4.82 | 106.25 |
| MoE 2.4B | A100，2 × 2 | (2,2,1) | 5.68 | 90.18 |

A40 的同键多计划样本 `wide_resnet_1B_512, 2_a40_2_n_2_d` 可查 6 条候选。原版 `search_max` 对发布库返回 20.309 samples/s、`plans=null`；CPU 探针以原始估计库形状复现 `KeyError`，以生成器 tuple 键复现 `AttributeError`，再通过进程内字符串键转换验证 6 条 AP 和指定 DP 查询。探针的转换限于该样本，应用方不能直接用它替换发布数据库。

校验样例覆盖精确测量键、无身份精确标量、估计键、V100 缺失、空列表、裸失败和无法归因的失败。`wide_resnet_1B_256` 的历史 A40 2×2 `(2,2,1)` 给出 31.72 s 测量值与 15.05 s 同键估计值。9 个测量键都能找到估计行，但测量与估计的配置血缘不全。该差异不用于全库误差校准。[逐行数据](AP_PROFILE_COVERAGE.csv)

## A 至 D

| 问题 | 结论 |
| --- | --- |
| A. 能否运行现有 AP 查询 | 发布 Simulator 可 CPU 查 `optimal`。公开并行度估计可由只读脚本精确查询。原始估计库无法直接接入原版 Simulator。 |
| B. 能否比较不同 AP 计划 | 可比较已覆盖且可唯一归因的均匀 PP/DP/MP 组合，也可比较同组合的多 GPU 形状。规划器完整计划缺少可与计时连接的身份。 |
| C. 能否建立计划级仿真 | `PARTIALLY_SUPPORTED`。可构建受覆盖限制的 GPU 布局与名义策略候选回放以及资源模型接口验证。主机资源约束需要独立数据，现状无法评测真实 CPU/RAM 感知的调度决策。 |
| D. 必须等待真实 GPU 的环节 | 新的 CUDA/HLO 算子和 NCCL 标定、完整并行策略实测、CPU/RAM 联合扫描下的吞吐变化、真实 checkpoint/重分布/编译切换和故障恢复。CPU 环境可先实现数据契约、查询、配置检查和可解释的缺测回放。 |

本轮止于计划候选证据与 CPU 探针，便于审核后决定下一阶段。
