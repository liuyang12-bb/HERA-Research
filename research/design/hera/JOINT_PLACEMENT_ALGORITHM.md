# 联合放置算法

本设计以 `(plan,binding,placement,transition)` 为决策单元。资源域 `d` 可以是节点、NUMA 域、物理 GPU、PCIe root 或 fabric/NIC 共享链路。用带 generation 的 ledger 快照核验窗口 `w` 的实际资源占用。对每个域都要求 `background[d,w] + controlled_footprints[d,w] ≤ allocatable[d,w]`。背景项只含本轮不参与决策的作业，受控占用明确展开旧、新及临时资源，避免重复计 incumbent。迁移前不把未来释放资源算作空闲。[统一契约](UNIFIED_RESOURCE_MODEL.md) · [弹性状态机](ELASTIC_RECONFIGURATION.md)

## 目标与排序

先遵守多域硬约束、租户可验证配额及已承诺 SLO，再按策略 class、归一化服务亏欠和等待时间做排队。秩相同按可兑现改进排序。固定预测时窗 `H`，对候选 b 计算 `progress_lower=min(remaining_steps, max(0,H−outage_upper) / iteration_time_upper)`。收益为相对 incumbent 增量，用相同 workload 步语义和已登记权重归一。将资源利用/碎片与 churn 当成本，在满足 SLO 的等价选择中优先更省的稀缺资源。缺性能界或转移时间时不主张正增益，允许经明确规则的可行冷启动或等待。同一策略的分数只在相同证据等级下比较。

## A. Event-driven constrained greedy

事件为 job submit/complete、容量/链路变更、合格画像发布、延迟告警和提交失败。每轮先更新 ledger 和节点候选索引，再评估少量受影响作业。

```text
for job in service_class_and_wait_order:
    candidates = bounded_candidates(job, resource_snapshot)
    placements = match_roles_gang(candidates, locality_and_free_vectors)
    feasible = keep_only_passes(placements, per_domain_and_phase_capacity)
    proposal = best_comparable_candidate_or_keep_incumbent(feasible)
    reserve_if_snapshot_and_generation_match(proposal)
    if reservation_conflicts:
        recheck_with_fresh_snapshot_or_defer(job)
```

匹配优先最难放入的 role，局部比较 node/rank、GPU SKU、CPU/RAM/NUMA 共置峰值及链路路径。首次放置或扩缩容均使用同验收。碎片成本可定义为经证据认证的剩余本地 gang 选项减少量，节点 GPU 空余本身只能做初筛。事件处理 bounded，保留 wait-based aging/retry 以减低饥饿；不能给没有可行计划的任务保证公平时延。账本提交用 generation 二次核验，可行性保证建立在已认证资源上界和当前可执行的隔离能力上。[Arena Scheduler](../../audit/arena/phase_a0_1/SCHEDULER_DEEP_AUDIT.md) · [Rubick policy](../../audit/rubick/MORPHLING_POLICY.md)

## B. Pareto + multi-resource shadow pricing

从同域的已可行前沿取各 job 选项，用价格 `λ[d,w]≥0` 计算 `score=progress_gain−Σλ[d,w]·normalized_footprint[d,w]−churn_cost`。同域价格按归一负载超出目标程度投影更新，统计离散资源阻塞并留 regime/步长记录。反复 demand query 的总量相加仍可能冲突，需通过可行性修复或小匹配，再用相同的 gang 提交流程。对长等作业引入 aging 和租户配额，价格不能替代准入或恢复保障。该法预期改善不同 SKU 和 NUMA/PCIe 域稀缺性匹配，收益要用相同候选集检验。

## C. Top-K constrained optimization / MILP

每作业的 Top-K 元素为具体 placement 和 binding，另纳入 `incumbent/defer`。二元 `x[j,b]` 选择一个选项，`Σ_b x[j,b]=1`。对每资源域/时窗 `Σ r[j,b,d,w] x[j,b] + background[d,w] ≤ capacity[d,w]`，r 包含选项在该窗口的旧保留、新资源及增量，background 只包含未参与该优化的占用。GPU ID 子域容量 1，NUMA、链路及 gang 映射由选项完整展开。约束 SLA、优先级、租户 quota、迁移并发和最小改善条件。以离散时间窗与可证下界进度做优化，在时限内保存可行 incumbent、bound 和 gap；下发前仍需对最新 ledger revalidate。用于小规模最优/可行对照，Top-K 之外无全局最优性承诺。[算法比较](ALGORITHM_COMPARISON.md)

## 有证据的反例

Rubick 的 Figure 7 使用 LLaMA-2-7B、全局 batch 16。该公开轨迹如下。只比较这些已观察行，其 GPU SKU、Host RAM 峰值及 threads→独占核数映射仍是 UNKNOWN。线程限制按 artifact 的实际配置轴解释。[公开读数，第 10、21–22 行](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/traces/llama7b_bsz16/placements.csv#L9-L22) · [Figure 7 如何取值](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/artifact/72_micro_benckmarks/Figure7.md#L73-L110)

| 已发布选项 | GPU 与形状 | CPU threads 档位 | 迭代时间 |
| --- | --- | ---: | ---: |
| `221`（PP=2,TP=2,DP=1） | 4 GPU，同节点 | 2 | 5.107 s |
| `zero-offload+gc` | 1 GPU，同节点 | 2 | 66 s |
| `zero-offload+gc` | 1 GPU，同节点 | 4 | 46 s |

**设计实验**选一个有 4 卡方案的候选域，用相同目标“达到迭代时限后最小化卡数”。以两次公开读数间的整个区间 `46 ≤ SLO < 66 s` 作为阈值，避免选臆造的资源需求。线程上限仅指允许配置档位，4 卡档的其它约束在这个投影测试里取其已观察布局。

- GPU-only 从同卡数的已知行选最快并隐去线程键，因此两个轮次都会选 1 卡的 46 s 记录。
- 在 CPU threads 上限 2 时，46 s 记录不适用，单卡 66 s 不能满足该 SLO。4 卡 `221` 是这个候选表里的可用选项。
- 在 CPU threads 上限 4 时，单卡 46 s 行满足 SLO。选择 1 卡 Offload+GC。该反例同时改变 GPU 数与计划，说明 CPU 档必须进候选比较。

这是对固定观测选项的反例证明，可以在 CPU 上仅做读表判断。它不声称这些线程数是物理最小 CPU 需求，也不推断 RAM 不足、GPU 型号或跨节点放置因果。完整准入仍应因所需主机值未知而返回 UNKNOWN。[最小验证与其它维度](MINIMAL_VALIDATION.md)
