# HERA 第一版资源契约增量

沿用 [A0.2 执行计划资源 schema](../arena/phase_a0_2/EXECUTION_PLAN_RESOURCE_SCHEMA.md)，追加以下来自 Rubick R0 的对照字段。本文件只描述数据。

| 对象 | 必要字段及来源 |
| --- | --- |
| 作业/计划 | `WorkloadFingerprint`、backend、train graph、全局 batch/microbatch、精度/优化器；`PlanID` 哈希含每 stage layer/rank、DP/TP、PP、重算、ZeRO 和 Offload。保留来源 `raw_strategy`、`source_row` 与覆盖域。 |
| GPU | SKU、数量、逐 rank/逐卡 GPU 显存 bytes、连接拓扑。Arena `ResourceQuota` 可做分配骨架。 |
| CPU | `reserved_millicores` 用于准入，`threads_per_rank` 属于计划配置，`cpu_seconds_per_iter` 和 `cpu_work_rate{unit}` 用于性能。Rubick 的 `n_thread` 与 optimizer 斜率只是有限域预测输入。 |
| 主机 RAM | `resident_bytes`、`peak_bytes`、`pinned_bytes`、`shared_buffer_id` 与 `numa_scope`；GPU 显存另列。`host_mem_bandwidth_Bps`、双向 `pcie_Bps`、GPU fabric rate 与容量分别保存。 |
| NodePlacement | 逐节点 SKU/capacity 资源，role/rank→node/GPU/NUMA/PCIe root。主机形状变化时需要重算，CPU/RAM 各自分配、有明确 reserved 和 actual 使用状态。 |
| Prediction | `metric/unit`、模型/数据版本、`measurement_status`（测量/估计/插值/请求/缺失/失败）、资源和拓扑条件、置信度。时间可照 Arena 按秒统一，原单位保留。 |
| Transition | `old_plan/new_plan`、old/new placement、generation、checkpoint bytes、临时 RAM/GPU 资源预算、restore/compile/迁移时间与错误分类。 |

## 数据约束

每条 resource requirement 必须声明证据类型、源版本、单位与 per-job/per-node/per-rank 作用域。每个节点可判定资源为角色固定开销 + 各 rank 私有开销 + 去重的缓冲区与转移峰值。未经测量的峰值应保持 UNKNOWN，该计划可做 GPU 性能回放，不能自动通过 CPU/RAM 可行性认证。

保留可查的纯 DP、均匀 DP/TP/PP 候选；优先把 GA、GC 和 ZeRO-DP 当策略属性，并保留 backend 区别。ZeRO-Offload 只有独立 CPU/RAM/PCIe 标定和迁移条件满足后进入资源可行候选。Rubick 的 `mem_strategy`、CLI 节点 RAM 配置、Pod 默认 request 均需独立记录语义。
