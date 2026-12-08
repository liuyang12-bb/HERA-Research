# 节点放置与拓扑

## Simulator 的两条放置路径

常规模型的 `schedule_job()` 按节点余 GPU 倒序尝试，已有 GPU 时只在当前匹配节点试；`res_matrix[g][1][0]` 带回 GPU 数和标签，节点 ID 重复 g 次。未放置时保留旧账本，若新作业则保持 pending。Llama7/30 与 T5-3B 用 `gpu_to_placements[g]`。键如 `4444` 表示 4 个节点各 4 卡，代码将段由大到小排序，用 free GPU 最少的节点堆逐一装入，随后由 `placements_to_plan` 确定策略标签。[morphling.py:127](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L127-L175) [morphling.py:389](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L389-L496) [llama7.py:91](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/models/llama7.py#L91-L106)

CPU/Host RAM 和节点有归属关系，但数值清单不包含 socket、GPU PCIe root、NUMA 节点、物理链路拓扑或不同型号容量。在本版 3D 路径中，CPU/RAM 列表按每 GPU 固定倍率展开，GPU 形状的可放置判断无法证明其它两类当前可用。`NodeInfo` 也没有 GPU type 属性。[job_info.py:48](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/job_info.py#L48-L56) [simulator.py:288](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/simulator.py#L288-L302) [morphling.py:420](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L420-L496)

## K8s Controller

`_create_pytorch_job()` 将 GPU node 名映射到 hostname，计算各节点卡数最大公约数作为每 Pod GPU 数，按 slot 给 Master 与 Worker 填节点注解。Offload 可接受 CPU ID 生成 Master/Worker CPU 注解。是否由外部调度组件执行 bind、NUMA 固定与 PCIe aware affinity，在公开树证据不足。[controller.py:418](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/controller.py#L418-L487)

HERA 的布局键应保存 per-node GPU SKU/count、实际 GPU ID/PCIe root、rank→GPU 与 stage→rank、CPU affinity、NUMA 具体域和主机峰值。对共享协调进程、rank-local optimizer 与节点缓存分别核算，资源形状变化后重新生成预算。
