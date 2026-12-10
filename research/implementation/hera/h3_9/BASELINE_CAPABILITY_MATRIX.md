# H3.9 原生能力与共同适配边界

| 系统 | 固定版本 |
| --- | --- |
| Arena | `87b09e9109158e351803a940ef089b75d581485a` |
| Rubick | `80e85248c65c1ae231e2cf8bbfe0918b7af45c98` |
| HERA 基线 | `a3db292732983723305e33def7c2b22d7eb401de` |

| 能力 | 固定源码中的行为 | H3.9 共同协议 |
| --- | --- | --- |
| Arena Crius 调度 | **原生支持**。按当前资源表拟合作业、处理结构化吞吐增益，`scheduler.py` 的 `_fit_one_job`、`_get_delta_thr`。 | 逐个允许形态调用原生拟合，按原生增益尝试，共同硬门验收。 |
| Arena GPU 类型、数量与节点 | **原生支持**。设备表含 GPU 类型和 locality，`_sort_partial_occ_nodes`、`_place_job`、`_get_best_locality`。异构集群、跨节点与同一作业混用 SKU 是不同能力，当前审计只确认前两项。 | 全部策略按作业固定 SKU 比较。Arena 的跨 SKU 配置选择及跨节点原生分支超出共同菜单。 |
| Arena 并行计划与查询 | **原生支持**。 `runtime/pipeline/planner.py::PipelinePlanner` 划分阶段、枚举设备逻辑形态。`db_querier.py::DatabaseQuerier.query_db` 使用模型、batch、SKU、节点数、节点内卡数与配置开关查询。 | 只投影与原始文件匹配的标量。DP/PP/张量并行组合及微批次不得从 GPU 数倒推。 |
| Arena 运行中迁移和重配置 | **原生支持**。 `_migration_search`、`_job_downgrade_search`、`_job_upgrade_search` 和 `_optimize_running_jobs`。 | 共同执行采用非抢占，正在运行的作业保持已有计划和租约。原生验证仍使用 Crius 全流程。 |
| Arena 资源准入 | **部分支持**。 `job/job.py::ResourceQuota` 表达 GPU 型号、个数和 locality，`_is_alloc_feasible` 查询 GPU/计划形态。该 quota 没有逐作业 CPU/RAM 域。 | HERA 账本外部校验模拟 CPU、RAM、VRAM。在原生提案被拒后，沿用有界同计划节点回退。 |
| Rubick 性能与执行计划 | **原生支持**。 `sched/morphling_sched/performance_model.py::PerformanceModel.get_plan_with_fixed_res` 使用 GPU 数、线程数、带宽和可选 placement 选择计划。`pred_throughput.py::ThroughputFunction.throughput` 与 `throughput_3D` 建模。 | 共同投影为每 GPU 数一行已知的可执行计划，并记录供斜率查询的同形态哨兵。原生拟合模型未移植到受控的 Arena 工作负载。 |
| Rubick CPU 敏感性和 Host Memory | **部分支持**。性能模型使用 CPU 线程并建模 optimizer/offload；Host RAM 不构成这套吞吐矩阵的单独预测轴。 `morphling.py::optimize` 统计 gpu/cpu/mem 占用，`allocate_for_3D_parallelism` 和 `allocate_3D` 使用资源向量。 `alloc_per_node`、`job_res_slope` 的普通路径按 GPU 及 `res_matrix[g][1][0]` 工作。 | 模拟物理 CPU/RAM 用 500m、1 GiB 整数单位传给原生节点和已接受租约反馈。普通初始路径外加同一硬门与有界回退。当前适配未接入 CPU/SLA 专用计划网格。 |
| Rubick GPU SKU 与节点放置 | **部分支持**。 `schedule_job`、`alloc_per_node`、`allocate_for_3D_parallelism` 使用节点余量和数目，常规 `JobInfo/NodeInfo` 无按节点 SKU 查询另一套同作业性能的轴。 | 每 SKU 一个原生策略实例，全局共享同一账本。`physical_node_by_native_index` 明示映射。当前适配器未接入跨 SKU 选型和 3D gang，未修改策略核心。 |
| Rubick 运行中重配置 | **原生支持**。 `scale_up`、`adapt_execution_plan`，`sched/allocator.py::_update_allocations`，`sched/controller.py::_detect_restart`、`_create_pytorch_job`。 | 共同执行不接入运行中迁移/抢占。原生模拟使用自己的进度与重配置语义。 |
| HERA 目录、搜索、硬门 | **支持**。 `hera/catalog::CandidateCatalog`、`hera/search::AnytimeSearch`、`hera/index::NodeResourceIndex`、`hera/placement/optimizer.py::JointPlacementOptimizer`、`hera/ledger/indexed.py::IndexedResourceLedger`。按计划与节点核对 GPU ID、SKU、CPU、RAM、VRAM、NUMA、链路和可选父池，并执行原子 lease。 | 同一硬门服务三套策略。HERA 也只看到共同固定 SKU 和两个已绑定形态。放置与形态由原搜索选定。 |
| HERA 目标与运行中变更 | `ScalableScheduler.schedule` 默认 `no-fragmentation` 按进度、CPU/RAM 占用评分。 `QueueAwarePlanSelector` 当前等待窗口最多 32、组合最多 256，使用已知释放计划有界比较。独立模拟器**当前版本不支持**运行中缩放/迁移。 | `queue-aware` 只跑两次补充比较。保留原有计数预算及默认协作墙钟设置。 |

源代码参考分别固定在 [Arena scheduler](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py)、[Arena planner](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py)、[Arena 查询](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py)、[Rubick MorphlingPolicy](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py)、[Rubick PerformanceModel](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py) 和 [Rubick controller](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/controller.py)。

原生能力审计以这些源码分支为准。实际跨 GPU 类型迁移的物理代价及原生批次标量具体 AP 策略留为未核实。共同适配的能力限制只约束本实验。
