# 最小 CPU-only 验证设计

本阶段给出用例与验收关系。只使用公开画像已有记录和新定义的决策/比较规则，不生成样本值，不把资源计划投影当完整 runtime 配置。

## 输入与可证明范围

| 场景 | 固定公开输入 | 决策与预期 |
| --- | --- | --- |
| S1 线程档位改变卡数/策略 | Rubick LLaMA-2-7B batch 16 的 `221,4,2,5.107`、`zero-offload+gc,1,2,66`、`zero-offload+gc,1,4,46`。只比较这些观测点。 | SLO 全区间 `46 ≤ target < 66`。最小化卡数。GPU-only 隐去线程选 1 卡；CPU 上限 2 档选 4 卡 `221`；4 档选 1 卡 Offload+GC。严格 Host RAM/NUMA 认证仍 UNKNOWN。用同目标做 B1–B5 对照。 |
| S2 GPU SKU 与已测 placement | A0.2 Wide ResNet 1B/512，`(PP,DP,MP)=(2,2,1)`、4 卡、2×2。A10、A40、A100 公开估计分别约 28.3756、22.5592、17.0093 s。 | 已覆盖 GPU-only 的排序，人为加入未知主机要求时应 abstain。没有同 plan/binding 的 CPU/RAM–SKU 证据，不能证明 CPU/RAM 归因的 GPU 型号切换。禁止借用 Rubick 行补值。 |
| S3 节点形状对照 | 同 S2 的 A100 `1_a100_1_n_4_d` 和 `2_a100_2_n_2_d`，同并行度，分别约 16.6915 与 17.0093 s。保留原始设备前缀、节点布局和行身份。 | 验证放置形状参与 GPU 画像比较。主机峰值及 NUMA/PCIe 映射缺失时，不能证明 Host RAM/CPU 改变具体节点，必须返回 UNKNOWN。 |
| S4 失败与空白路径 | `111,1,2,0`、`111,1,4,0` 两行，Arena 估计库 `-1 / +inf` 与已报告重复冲突。 | 0、-1 和 +inf 不可参与速率换算。无唯一计时/精确 plan ID 统一显示缺证据。不允许扩大候选到近似 GPU or batch。 |

[Rubick 公开样例](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/traces/llama7b_bsz16/placements.csv#L9-L22) · [Arena A0.2 候选表](../../audit/arena/phase_a0_2/AP_CANDIDATES.csv) · [Arena 覆盖缺口](../../audit/arena/phase_a0_2/AP_PROFILE_GAPS.md)

## 基线和消融

| 基线 | 可执行测试时使用 | 可比性 |
| --- | --- | --- |
| B0 Arena 原版 | 固定发布 Simulator/DatabaseQuerier 在其单独原生输入上使用 `optimal/search_max`。用现存 CPU 回放记录及 A0.2 query probe 验证。 | 报原生 fallback、GPU-only 路径。它不消费 Rubick workload 和完整 HERA execution plan。 |
| B1 Rubick 原版 | 固定 `MorphlingPolicy` 与 `Application` 的原生模型/轨迹查询。Figure 7 的原选择流程是独立微基准，可复用其输入行做投影限定结果。 | R0 的原 artifact 调度条件、GA fallback 与估计另报。论文式 CPU+RAM 支持另作强对照条件，不能用公开代码缺口替代原论文。 |
| B2 GPU-only | HERA 同样本同目标，屏蔽 CPU/RAM/链路需求，固定可见 rank/GPU shape；同键只按公开端到端值排序。 | S1 的 46 s 属于线程隐藏后最佳观察配置，记录实际档位不可核验或违反 cap。 |
| B3 GPU+CPU | 对齐 exact CPU threads 的测量点，不换算独占核数。不同时满足 cap 和原 SLO 的选项失配。 | S1 可判定 GPU 数量和 plan 切换。S2/S3 的 CPU 需求缺失直接标 UNKNOWN。 |
| B4 GPU+CPU+RAM | B3 加每节点/阶段 host peak，禁止用计划名称或请求常量补齐。 | 公开数据条件下严格 PASS 集为空的样例需显式给 UNKNOWN 数和原因。不能排名强行部署。 |
| B5 完整联合 | B4 再加 NUMA、PCIe、fabric、GPU rank/拓扑与原子过渡约束。 | 公开输入只能验证拒绝/未知规则、既有配置的性能排序和原生基线。联合放置真实改变需 H2 的同域配对标定。 |

## 验收与报告

1. 按记录源版本、行索引及直读值锁定候选。分别评估原生 baseline 和同候选池的消融，不跨 Rubick/Arena 栈直接做性能归一比较。每项注明 `MEASURED/ESTIMATED/INTERPOLATED/CONFIG/UNKNOWN`。
2. 枚举 `46≤SLO<66` 的阈值端点关系和 2/4 档，输出候选过滤原因、选中卡数、plan 名、预计是否满足时限。S1 判定 B2 与 B3 在低档选不同的数量和策略。禁止把历史 2/4 threads 当全作业芯片亲和或 RAM 事实。
3. 对每用例记录 SKU、GPU 数、plan、layout 四列 changed，以及边界原因。标识可证明（S1）、仅 GPU 估计排序（S2/S3）、UNKNOWN 或不可行（S4）。没有有效比较的用例不算入收益率分母。另记原版故障、缺测率、拒绝原因和计算时间。
4. 进入实测后，最少配两种有同 workload/plan 身份的 GPU SKU；两种已有拓扑配置和明确可用的逐节点 host 资源，复验 CPU/RAM 造成 SKU 与 placement 改变。加入主机资源超过单节点、但等量分散于其它节点的反事实配对。仅使用实测的 envelope 和清楚声明的容量快照，比较实际完成时延和故障率。
5. H2 的离线原型只做 schema、只读抓取、可行性和选择比较。以本报告的预期关系开发最小断言，并把更完整的测量列为研究闸门。[标定协议](EVIDENCE_AND_CALIBRATION_PLAN.md)
