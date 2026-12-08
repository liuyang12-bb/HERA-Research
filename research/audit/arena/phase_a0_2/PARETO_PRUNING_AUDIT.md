# Pareto 前沿与剪枝的代码判据

输入为 `_parallel_plan_hints[partition][stage][shape]` 与 `num_micro_batches`。每项包括理想 GPU fraction、已分配卡数、计算负载、阶段内周期通信、附加通信与相邻阶段通信。`gen_pareto_plan_set_for_tuning()` 遍历完整或逐层组合。后续阶段会过滤不可执行 hints、对称 quota 和 universal shape 约束。输出格式为 `plan_hashkey::per_stage_shape_hashkeys`。[cell.py:448](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L448-L529) [cell.py:579](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L579-L619)

| 指标 | 实际计算 |
| --- | --- |
| 计算不平衡 | `sqrt(sum_s((stage_gpu_fraction - allocated_gpu_s)^2))`，以 Roofline 派生的 GPU 分数表示计算 load 偏差。 |
| 代用通信成本 | `inter + (microbatches - 1) × intra`。`intra = max(periodic_stage_comm) + sum(extra_stage_comm)`。多个阶段时 `inter = sum(inter_stage_comm) + 0.5 × std(inter_stage_comm[:-1])`。相邻 logical shape 变化时内通信分项乘 `1.1`。 |
| 不可行 | hint 的理想 GPU fraction 为空返回极大值对。显存是可行性门槛。 |

执行 GPU 核时延、CPU 核/RAM、切换开销均未进入 Pareto 的两项目标。[cell.py:709](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L709-L772) [planner.py:1178](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1178-L1355)

- 一般支配条件使用两个 `<=`，没有至少一个严格变优的要求。若 `_cannot_determine_comm_dominating_relation()` 认为通信不足以判定，则退化为 `target_l2 <= 0.1 × other_l2`。前者比较估计通信与计算负载比例，单 GPU stage 直接判通信不显著。[cell.py:621](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L621-L707) [cell.py:774](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L774-L884)
- 每加入超过 `max_plan_set_size` 的项时立即聚类，默认上限 32。`_cal_edit_distance()` 对齐层 ID，统计 stage ID 有几处不同，代码实际是固定对齐的 Hamming 型计数。距离相同选合计 L2 较大的 pair，再看合计通信；随后从 pair 淘汰 L2 更大的项，同值淘汰通信更高或相等的首项。裁剪与遍历顺序有关。[utils.py:316](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/utils.py#L316-L325) [cell.py:670](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L670-L675) [cell.py:885](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L885-L986)
- planner 的早期 `_gen_auto_pipeline_plan()` 先以阶段内通信过滤分区。Cell 的 `_query_hints()` 才把阶段间与阶段内提示合成总通信成本。Pareto 选完后只存计划字符串，缺少原始 hints，无法从 156 条发布字符串重算并验证当时的 Pareto 支配关系。[planner.py:1007](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1007-L1055) [runtime_profiler.py:783](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L783-L807) [公开计划计数](AP_PROFILE_COUNTS.json)

## 通信层次

粗粒度 `Cell.estimate_comm_time()` 依据 GPU 类型、mesh 节点数、每节点卡数选择 offline table，可带 `_ib` 后缀。它用 all-reduce 近似，表内线性插值，超过表范围以最大测量规模分块加余项。HLO 明细另使用 replica groups、ranks 和跨节点 stage-edge 标记选择集合通信与 P2P 表。P2P 表缺跨节点形状时有同节点表兜底。两条信号都与 GPU 通信有关，未提供 CPU 内存带宽或 offload PCIe 画像。[cell.py:989](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L989-L1050) [runtime_profiler.py:891](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L891-L998) [hlo_profiler.py:649](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/hlo_profiler.py#L649-L811)
