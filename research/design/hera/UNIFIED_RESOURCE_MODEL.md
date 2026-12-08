# 统一执行计划与多资源模型

一个可准入候选绑定 `(Job, PlanID, GPUConfigurationID, BindingID, NodePlacement)`。`PlanID` 表示完整的训练执行语义和 GPU 形状，`BindingID` 绑定 CPU/RAM/带宽选项、布局等价域和标定版本。改变 GPU SKU、卡数或抽象布局形状会产生新 PlanID 并触发重新取证。改变实际节点、CPU 或 NUMA 资源时重新解析绑定和容量，若版本化等价域允许才复用已验证的资源包络。这样 CPU/RAM 在比较 GPU 候选前进入可行性判断。[JSON Schema](RESOURCE_SCHEMA.json)

## 证据分类

| 类别 | 使用范围 |
| --- | --- |
| 源码实现 `SOURCE_IMPLEMENTATION` | 固定版本能核对调用或字段，例如 Arena 的 GPU slots、Rubick 的多资源列表。源码存在的默认值或推断公式有独立来源，不能充当实测需求。 |
| 公开画像 `PUBLIC_MEASURED / PUBLIC_ESTIMATED` | 仅在已有证据键和域内比较。Arena 发布标量、均匀估计与调优计划字符串分别留存，Rubick 有带 threads 的读数、拟合系数和配置请求。 |
| 需要重新测量 `CALIBRATED_MEASURED / CALIBRATED_ESTIMATED` | 只有完成测量或在已验证有效域中推导后才能赋值。当前欠缺的字段使用 `UNKNOWN`。 |
| 设计假设 `DESIGN_ASSUMPTION` 与用户声明 `USER_DECLARED` | 前者用于算法和验证控制，后者可表示 SLA 和有实施约束的声明资源。两者有自己的版本和作用域。 |

## 对象契约

每个对象有整数 `record_version` 和可追溯 `sources[]`。Schema bundle 固定 `schema_version=1.0.0`。标量观测采用 `Metric{status,value,unit,sources,reason?,lower?,upper?,bound_semantics?}`。`UNKNOWN` 或 `FAILED` 时 value 为 null 并带原因。已知 0 仅用于物理上可以为零且有来源的量。结构身份、来源 revision、版本和单位必填。

| 对象 | 字段、类型与单位 | 作用域、来源和 UNKNOWN |
| --- | --- | --- |
| Job | `job_id,tenant_id,model_revision,input_signature,dtype,optimizer_signature,training_semantics_version,policy_class` 为字符串；`workload_fingerprint` 为摘要；`global_batch_samples,remaining_optimizer_steps,admission_generation` 为整数；`step_slo` 秒/optimizer step；`active_binding_id` 为摘要或空 | per-job，提交配置及进度回执。SLO 可未知，未分配时 active binding 为空。训练身份和步数语义必须明确。 |
| ExecutionPlan | `plan_id,workload_fingerprint,gpu_configuration_id,execution_options_sha256` 摘要；backend、版本、pipeline schedule、checkpointing 模式；PP、microbatch、GA、ZeRO stage 为整数。`stages[]` 包含算子、rank、TP/DP 与 partition version。`offload` 包含目标、对象、pinned 策略和实现版本 | per-job plan，编译清单或可复验原生计划。完整执行语义必填。A0.2 三元组和 R0 标签以外部画像证据保存，缺层划分的记录不会被提升为完整 PlanID。 |
| GPUConfiguration | `groups[]` 按 node role 记录 SKU、架构签名、GPU 数和每卡显存容量 bytes；`total_gpus` 整数、软件栈和拓扑 class | 每卡容量来自库存，需求随 `NodePlacement.nodes[].ranks[].vram_reservation` 绑定到具体执行计划。容量或需求未知的位置暂停准入。`HOMOGENEOUS` 用于初版；`MIXED` schema 可表达不同 role 的 SKU 向量。 |
| CPURequirement | `reserved_cpu` 整数 millicores，`worker_threads` 整数线程，`cpu_work` CPU-s/optimizer step，`cpu_rate` 指定 work-units/s，另有工作单位和 affinity policy | `scope` 可标 per-job、per-rank、per-GPU、per-node、NUMA 等。值来自请求、cgroup/CPU 注册、实测或标定。线程数和 CPU-s 不推导出保留 CPU 核数。 |
| HostMemoryRequirement | `resident,peak,pinned` 为整数 bytes，NUMA 策略、分配类别、共享身份和 phase | 按作用域和阶段计量，来源为实测 RSS/PSS、cgroup 归集与缓存记录。pinned 通常是峰值子集，须验证计数关系。不能用 GPU 显存或内存带宽推算 Host RAM。 |
| BandwidthRequirement | `channel,direction,sharing_domain_id,phase,enforcement`；`bytes_per_step` bytes，`minimum_rate,burst_rate` bytes/s，`duration` seconds | 记录作用域及流量路径。主机内存、PCIe、GPU fabric、跨节点网络和 checkpoint I/O 各有共享域。保留带宽需要可执行策略，best-effort 可未知但不能声称有下界。 |
| NodePlacement | `placement_id,capacity_snapshot_version,topology_snapshot_version,assignment_generation,apply_status`；`nodes[]` 包含节点角色、rank→GPU/SKU/NUMA/PCIe root、cpuset、路径、每 rank 显存需求 bytes 与 requirements id | 具体节点、设备和链路的 gang placement。来源为调度快照和状态回执。未知资源域只在相应计划明确无要求时允许使用；要求有 locality 或保留时待核实。 |
| PerformancePrediction | `prediction_id,model_version,allocation_signature,contention_signature,workload_fingerprint`；`iteration_time` seconds/optimizer step，`throughput` samples/s，`components[]` 与 `overlap_model_version` | 精确 BindingID、placement 等价域和并行条件。支持测量、估计和未知，组件不隐式相加。raw profile 无完整身份时仅能作为投影比较。 |
| TransitionCost | `transition_id,old/new_binding_id,old/new_placement_id,transition_model_version,mode,allowed_checkpoint_format`；checkpoint bytes、丢失/重放步数、outage seconds；`phases[]` 各给耗时、增量需求 ID 与逐设备增量 GPU/显存预留 | 有方向、与拓扑及容器/后端版本绑定的边。容量峰值来自实测或经认证包络，时间分项可未知。尚无对应证据时，拒绝以热切换或内存复用假设放行。 |

## 身份、逐节点核算与准入

- 使用版本化的规范 JSON 及 SHA-256。`workload_fingerprint` 包括模型 graph、输入、dtype、训练语义。`plan_id` 包括这个 digest、backend、stage/mesh、batch 数值和实际资源模板的 GPU 配置身份。`binding_id` 还包含选定 threads/cpuset 策略、内存和带宽设置、拓扑等价域与需求编译/标定版本。实际 node ID 与时刻归属另有 `placement_id`。Hash 计算不纳入计量结果、行序噪声或时间戳，字段顺序和数组顺序规则由 manifest 版本定义。
- 对每节点/NUMA `d` 和阶段窗口 `w`，`D[d,w] = Σ Exclusive(d,w) + Σ UniqueShared(d,w)`。独占项按 role/rank 与 GPU 映射展开，per-job owner 如 head 只计一次，per-node 缓冲只在同节点共享域中去重。跨节点副本分别扣。已计入 peak 的 pinned 不再加到 host peak；pinned cap 若有单独规则则作为第二种约束。不同时间峰值可否互斥由时间证据决定。
- 分别校验 GPU slot owner、每卡显存、每 node/NUMA 的 CPU quota 与 Host RAM、共享 root/NIC/link 上可保留带宽和硬 affinity。`existing + transition/target demand ≤ allocatable` 必须在每个相关域成立。全局总容量只做先验拒绝。
- 可行性为 `PASS / FAIL / UNKNOWN`。已知某项超预算时 FAIL；在尚无 FAIL 时，只要必需项缺已认证上界、容量、拓扑或单位映射就 UNKNOWN；准入只使用 PASS。公开 exact row、预测排名和经济性推导都不能解除容量未知。非必需 best-effort 链路未知时，性能结果可保持未知或采用已验证的保守排名。
- JSON Schema 校验类型、单位和状态。另需语义验证 PP 和 stage 对应、rank 唯一性、引用存在及一致、有向拓扑和 group slots、`lower≤value≤upper`、CPU policy 与物理单位、`pinned≤peak`、版本兼容和 gang 账本原子性。这些约束跨对象，故不由 Schema 规范单独保证。[Draft 2020-12](https://json-schema.org/draft/2020-12)

证据入口包括 Arena A0.1 的节点 GPU ledger，A0.2 的缺失键审计和 Rubick 的 CPU 网络轴及默认 RAM 账本。[A0.1 资源字段](../../audit/arena/phase_a0_1/RESOURCE_MODEL_DEEP_AUDIT.md) · [A0.2 画像缺口](../../audit/arena/phase_a0_2/AP_PROFILE_GAPS.md) · [Rubick 账本](../../audit/rubick/RESOURCE_LEDGER.md)
