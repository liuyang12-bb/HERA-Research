# HERA 最小统一数据契约

这是设计稿。字段建议用于导入 Arena/Rubick 结果及后续记录实测。

| 对象 | 必备身份与字段 | 单位与约束 |
| --- | --- | --- |
| `Job` | `job_id, workload_fingerprint, model_family, model_revision, parameter_size, sequence_or_input_shape, dtype, optimizer_config, global_batch, remaining_steps` | 版本化 fingerprint 绑定模型图和训练语义；每次输入变更产生不同工作负载标识。 |
| `ExecutionPlan` | `plan_id, workload_fingerprint, backend_version, strategy, microbatch, partitions[], stages[], checkpointing, optimizer_sharding, offload, mesh_constraints` | stage 含 layer range、GPU quota、DP/TP 或 MP、rank roles；区分 ZeRO stage、gradient accumulation 与 activation checkpointing。暂缺的项记 `UNKNOWN`；完整 plan 与三元组代理使用不同的 `kind`。 |
| `GPUConfiguration` | `gpu_sku, gpu_count, per_node_gpu_layout, gpu_memory_bytes_by_role, topology_class, interconnect, driver_stack` | GPU 数用匹配 device slots；显存逐卡核算。支持有序 node/rank manifest 与 future mixed SKU；Arena 输入限定同型。 |
| `CPURequirement` | `scope, role, min_reserved_millicores, preferred_reserved_millicores, cpu_seconds_per_iteration, cpu_work_rate_kind, cpu_work_units_per_second, platform_class` | millicores 用于调度配额，CPU-s/iter 用于服务耗时，吞吐带具体量纲和 benchmark（如 token/s、optimizer updates/s）。线程数属于运行配置，可携带且单独计量。 |
| `HostMemoryRequirement` | `scope, role, resident_bytes, peak_bytes, pinned_bytes, host_memory_bandwidth_Bps, numa_scope, lifetime` | 容量 bytes；辅助的带宽单独以 B/s 表达。pinned 是 resident/peak 的子集时通过同一 buffer ID 标记，防止双算。保存稳态和转移阶段单独峰值。 |
| `NodePlacement` | `placement_id, node_role_to_node, rank_to_gpu, stage_to_ranks, numa_node_by_process, socket_or_pcie_root, affinity_constraints, fabric_class` | 相同总卡数的不同拓扑保有各自身份。GPU、CPU、RAM、PCIe 需求按实际 rank/role 解析。 |
| `PerformancePrediction` | `plan_id, gpu_config_id, placement_signature, host_allocation_signature, phase, iteration_seconds, samples_per_second, uncertainty, source, version, status` | 精确训练单位和评测范围随记录；可标明 `MEASURED/ESTIMATED/UNKNOWN`。Arena 查询状态另外保留。切换记录使用 `(old_plan, old_placement, new_plan, new_placement)`。 |

每条值还带 `evidence_ref、measurement_scope、unit、validity_domain`。`resource_requirements` 与性能预测分别建模，允许某项有可追溯时延而容量未知。GPU 显存、主机 RAM 容量、主机内存带宽分属不同字段。主机 NUMA 和 PCIe 拓扑也可做可用性门槛。

## 作用域、汇总和分摊

- **per-job** 适用于全作业只建一个的协调进程、全局数据索引等。通过角色分配到承载节点，常见为 head。明确副本数与共享语义后才分摊。
- **per-GPU / per-rank** 适用于数据加载 worker、优化器线程、rank-local staging buffer 等。对 node 的 rank/device 映射逐条累加，函数参数包括 GPU SKU、plan、shard degree、batch。一个 GPU 多 rank 时先按 rank 绑定，再做明确去重。
- **per-node / per-stage** 适用于共享缓存、进程管理、NIC buffers 和阶段局部 offload。共享组在指定节点计一次，跨节点复制逐节点计。job 总量可作报表。节点可行性依据每节点和每 NUMA 域局部容量与峰值。
- 某节点资源预算的一般形式为 `required(node) = sum(unique node-scoped buffers/roles) + sum(rank contributions on node) + sum(job-scoped roles placed on node)`。非同时峰值可在有时间窗口证据时合成；没有时间证据则用明确保守估计或 `UNKNOWN`。带宽用方向、并发窗口及共享域进行容量比较。
- Offload 描述 `objects=params/grads/optimizer/activations`、目的地 CPU/NVMe、sharding/replicas、迁移粒度、pinned capacity、每迭代 H2D/D2H bytes、每方向峰值 B/s、PCIe root/link、NUMA 容限。实测吞吐应绑定并发通信和同 root 负载。
- 变更 GPU 数/型号后，对照每阶段 DP、TP、PP、optimizer shard 和 node mapping 重新计算或查询。不同 GPU 的效率和显存余量可能改变 buffering 或 offload；同型 GPU 的同三元组也可能因各节点 rank 分布有不同主机峰值。
- join 必须匹配工作负载、完整 plan hash、GPU SKU/数量、拓扑、软件版本和资源开关；host allocation 是预测输入。来源未知或缺少分配身份时仅提供外部证据标签，不由近邻填充容量或 CPU 资源需求。
