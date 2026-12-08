# HERA 第一版的证据适配

## Arena

`Job + ResourceQuota` 提供 job 标识、模型、batch/剩余步数、GPU 类型/数量/局部性。`Cell + PipelinePlan` 提供层区间、stage/mesh 与 stage 形状的构件。`estimate_all` 可导入 `UniformParallelismEvidence` 概念上的受限计划记录，键保留完整原始设备字符串和 tuple 行索引。主机需求、stage 分区、精确训练参数与转换成本为空。`optimal` 单独作为 GPU 形状级 baseline。两类证据均无从直接派生主机容量。[job.py:25](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L25-L58) [job.py:93](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L93-L142) [cell.py:28](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L28-L77) [planner.py:1064](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1064-L1083)

## Rubick

Rubick 证据固定在 `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`。阅读表层接口后可以确认下列输入和边界。

| 源码入口 | 可映射契约 |
| --- | --- |
| `PerformanceModel.get_plan_with_fixed_res(num_gpus, n_thread, bandwidth, placement)` | 以 GPU 数、CPU threads、bandwidth 档位和可选布局评估 DP/TP/PP、GA/GC、ZeRO-DP/Offload 的组合。产物 `res_matrix[num_gpus][n_thread][bandwidth]` 保存吞吐、策略、资源；`res_matrix_3D` 保存布局结果。不可将这里的粗粒度 bandwidth 直接赋给主机内存带宽。[performance_model.py:57](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L57-L141) |
| `transform_strategy()` | 解析策略、张量/流水线方法和内存节省手段。返回模型参数是策略标签与预测条件，HERA 仍需保存每阶段分区或层级 plan fingerprint。[performance_model.py:192](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L192-L240) |
| `get_node_unrequested / get_pod_requests` | 独立维护 pod CPU、memory、GPU 请求量。保留 K8s 资源单位与节点级账本，适配时显式换算到 millicores、bytes、整数卡。源码另有固定 bandwidth 值。[resources.py:9](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/resources.py#L9-L87) [resources.py:115](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/resources.py#L115-L129) |
| `simulator.Job.step() / reallocate()` | step 接受 `used_gpus, used_cpus, used_mem`。部分路径从 CPU 分配推每 GPU 线程数，reallocate 更新 plan 与 placement。如何将容量用于每个策略的拟合需后续逐路径追踪。[job.py:152](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/job.py#L152-L235) |
| 公共 benchmark 配置 | DeepSpeed Offload 配置是机制证据。CPU/RAM 的峰值、NUMA 放置和 PCIe 负载仍需逐字段测量与适配，另存来源。[ds_offload_gpt.json](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/benchmark/models/train_code/megatron/examples/gpt_with_pile/ds_offload_gpt.json) |

## A0.2 之后的模块边界

1. **GPU 无关即可做**。实现版本化 schema、键/单位校验、读取 public metadata 与带不确定性/缺失状态的 CPU replay。以公开记录验证查询、同一计划映射多 GPU 形状及局部 placement 约束。未测资源只作为未知约束或有明确来源的独立输入。
2. **等待补充证据**。建立以 plan+GPU+布局为索引的 CPU 核数、主机 RAM 峰值、带宽、checkpoint/重分布 cost。先从 Rubick 源核实其 CPU 与内存作为模型变量或调度请求使用的路径，再决定哪些已有原始数据可适配。真实含 Offload 的吞吐和迁移须由 GPU 集群测量。
3. **进入 Rubick 深度审计**。它的资源→策略接口与节点资源账本补足 Arena 未覆盖的约束。先追踪 `PerformanceModel.transform_strategy → application throughput → resource accounting`，检查其公开 trace、训练配置与实际代价模型的单位和取值范围。完成字段/来源对照后，再确定 HERA 联合资源模型的实测缺口。[最小契约](EXECUTION_PLAN_RESOURCE_SCHEMA.md)
