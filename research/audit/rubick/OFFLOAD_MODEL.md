# Offload 的 CPU、PCIe 与 RAM

- `zero_type=1` 时每卡 CPU optimizer 模型为 `k_os_offload·P/(G·t)`。GPU 数增加时，每 GPU 的 optimizer shard 所需工作量按 `P/G` 变化；线程预算是每 GPU 的输入，作业实际总预算仍需随 rank 归集。[pred_throughput.py:95](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L95-L170)
- PCIe 项 `O=4(P/G)/B_pcie`，加入 sync、optimizer/swap 两个不同阶段。代码不区分 H2D/D2H 的测量时间、PCIe root、CPU socket、NUMA 或 pinned RAM。GPU 同步的 b=0 与 b≠0 选择的是另一组链路参数。[pred_throughput.py:178](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L178-L247)
- DeepSpeed 示例为 stage 2、`offload_optimizer.device=cpu` 与 `pin_memory=true`。它说明 optimizer state 的机制。CPU/RAM 实际使用要量化参数、梯度、optimizer states、buffer 和各 rank 副本。模型的 mem_strategy 既无逐行测量血缘，亦不等于 GPU 显存门槛或主机带宽。[ds_offload_gpt.json](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/benchmark/models/train_code/megatron/examples/gpt_with_pile/ds_offload_gpt.json) [llama7.py:33](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/models/llama7.py#L33-L49)

BERT 在 4 GPU、b=0、1/4/8 threads/GPU 的原模型查询中，Offload optimizer 预测约 **352.839 / 88.210 / 44.105 ms**，PCIe 分项约 **5.011 ms**。普通 DP/ZeRO-DP 的模型输出对线程数不变。Llama7 同条件下的模型 PCIe 分项约 6,694 ms，已发布系数把 CPU optimizer 项拟合得很小。它们均是公开系数的预测复跑结果。[CPU 模型输出](CPU_MODEL_PROBE.json)

Arena 使用 JAX/Alpa。可以借鉴 CPU shard/threads、通信和数据移动的分解，重新标定其训练栈。系数、bucket 行为、CPUAdam 语义和 RAM 默认配置均依赖 Rubick 实现和硬件域。
