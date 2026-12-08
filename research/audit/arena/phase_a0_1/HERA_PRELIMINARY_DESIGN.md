# HERA 初步设计（待人工审核）

目标是在同型 GPU 几何、构造的训练计划和每节点主机资源之间建立可验证的联合决策。该设计不改变 A0.1 的 upstream，也不提供新调度器实现。

## 保留的约定

使用 Arena 的 Job、位置快照、时间轮、到达/完成事件及现有边际收益含义；尺寸和型号先由原有查找提出可执行形状。把一项候选决策表示为 (job_id, plan_id, GPU slot mapping, per-node CPU/RAM, prediction, state version)。GPU owner、CPU cores、host bytes 在每个节点受硬容量约束。GPU 显存为设备约束，最后选择接受所有权和资源条件都满足的提交。[原事件循环 · scheduler.py:3462–3533](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3462-L3533) · [已有 GPU 几何 · scheduler.py:1351–1415](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1351-L1415) · [快照及提交接缝 · resources/resource_interface.py:32–65](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/resource_interface.py#L32-L65)

## 有界联合搜索

| 门槛 | 决策规则 | 复杂度与保真 |
| --- | --- | --- |
| GPU 类型/几何 | 在已有的 type/count/locality 候选中，按 GPU slot 与 VRAM 容量剔除不可行，保留当前状态作为回退。禁止将 A40 和 A10 当作相同速度。 | 复用已知 2 的幂规模、迁移预算和到达/完成分步。初始仅对已放置/已测形状评估主机计划。[形状 · scheduler.py:471–488](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L471-L488) · [深度界 · scheduler.py:3151–3172](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3151-L3172) · [profile 几何 · db_querier.py:102–140](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L102-L140) |
| 执行计划 | 离线按 (模型,batch,类型,形状) 组织最多 K 个代表计划。按可行集做 Pareto 去除同时更慢、更耗 CPU、RAM 或迁移成本的候选。节点角色或 NUMA 约束不等价时保留不同类别。 | 运行时不展开所有 stage 组合 × 训练策略 × 每节点 CPU/内存。CPU 只取敏感曲线上的少数 breakpoint，RAM 使用实测需求阈值，不作为被额外分配以提高得分的连续变量。[既有候选思想 · runtime/cell/cell.py:448–552](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L448-L552) · [稀疏资源曲线 · sched/morphling_sched/performance_model.py:112–190](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L112-L190) |
| 节点配对 | 对每个实际位置判断每节点 CPU/RAM 余额，先扣除承诺的 GPU 关联内存，给过程角色附加 CPU 线程；offload 需要在 GPU 近端核/内存域上满足最低限。 | 在确定几何的少量备选节点上筛选，防止仅用集群总量产生不可行配置。缺 CPU/RAM 画像标 UNKNOWN；compatibility case 显式关闭多资源维度。[节点扩展点 · resources/resource_abs.py:55–89](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/resource_abs.py#L55-L89) · [逐节点空余表 · sched/morphling_sched/policy/morphling.py:18–46](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L18-L46) |
| 优先级和稳定性 | 在被准入的候选中保留原事件优先级，比较旧/新计划的吞吐差。同时记录预测的停训秒数、checkpoint 流量与迁移时的临时峰值。对多次连续不确定变化设冷却，不在 A0.1 修改旧评分。 | 预估有效收益可在同一观测窗口按停机时间折算。主机资源改变导致重编译、绑核或回退时需要进程确认。[既有增量 · scheduler.py:184–272](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L184-L272) · [重配置开销 · scheduler.py:345–410](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L345-L410) · [资源变化导致重启 · sched/allocator.py:95–133](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/allocator.py#L95-L133) |

若候选 GPU 几何上限为 G、每几何保留 K 个计划且最多检查 P 个位置，在线节点可行性检查规模由 G×K×P 及参与节点数限定；主机 RAM 是约束，CPU 核只遍历预先筛过的切点。此处是待验证的接口预算，具体 K、P 和质量损失为 UNKNOWN。避免对无覆盖情况假定能线性插值。

## 提交与实验顺序

1. **资源守恒。** owner 与资源账在同一版本上提交；竞争和迁移同时持有旧、新资源的时刻须单独验证。dispatch 失败重置或保留旧方案，release 按 job_id/attempt 幂等。先用 CPU-only 仿真熟悉失败路径。[已有提交边界 · resources/resource_interface.py:45–65](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/resource_interface.py#L45-L65) · [已有回收边界 · scheduler.py:1260–1324](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1260-L1324)
2. **最低对照。** GPU-only 回归用 A0.0 两作业和 A0.1 原始超集。下一步加入 CPU/RAM capacity 的 trace 约束校验，输出可再现的容量失败原因、完成数、JCT、计划切换和吞吐。查看设备变化与 host 资源分配之间的因果分离。 [本阶段对照证据](A0_1_SIMULATION_AUDIT.md)
3. **计量校准。** 有真实测试条件后测 GPU 型号、线程数、主机 RAM 峰值及 offload 数据路径。比较固定计划与联合计划，覆盖负载、绑核、跨节点变化和回滚。需要先支持 offload 的 PCIe/NUMA 画像再解释其效果。 [Rubick §4–5](https://proceedings.mlsys.org/paper_files/paper/2025/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf) · [offload 代价结构 · sched/morphling_sched/pred_throughput.py:95–169](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L95-L169)
