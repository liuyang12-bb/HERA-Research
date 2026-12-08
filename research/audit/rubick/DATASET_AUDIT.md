# 公共数据与覆盖矩阵

[PROFILE_COVERAGE.csv](PROFILE_COVERAGE.csv) 包含源路径与行号、模型、GPU SKU、GPU 数、布局、CPU 线程、带宽档、原策略和计时/请求状态。字段缺省保留为空，每个源维度按自己的单位读取。

| 证据类型 | 实读计数/内容 | 用途及边界 |
| --- | --- | --- |
| `PUBLISHED_PROFILE` | 9 个 `placements.csv`，539 行。BERT 72、GPT2 74、Llama30 11、Llama7 48、Llama7-bsz16 21、RoBERTa 120、T5 92、T5-3B 6、ViT 95。 | README 称预采集时间，逐行采样过程和 GPU 型号未编码。4 个零等无效行不算有效性能。21 条 Llama7-bsz16 有 `cpu_threads`，Figure7 将该轴与每卡线程网格对应。 |
| `CALIBRATION_PROFILE` | profile 配置/数据 CSV 逐行配对 37 行，7 个模型目录；config 含 GPU 数、线程、参数尺度、zero_type。`llama7b` 与 `llama30b` 的 config 和 data 各自字节相同。 | 用于离线 fit，二者不能作独立的大小对照。`history.csv` 另有 7 行预拟合参数。batch 是 fit 配置列。 |
| `WORKLOAD_REQUEST` | 4 个 workloads 共 1,228 条提交配置，naive 10、base/bp/mt 各 406，含 GPU/CPU/带宽/策略请求。 | 配置与工作负载输入，无实测 CPU、RAM 和 host 带宽含义。 |
| 预测 / 模拟 | `res_matrix` 和 `res_matrix_3D` 来自运行时模型或预设常量；`CPU_MODEL_PROBE.json` 保存 96 点受限预测。 | 已发布实验日志与预测是不同 evidence。R0 不复跑整套 cluster experiments。 |
| 插值 / fallback | `Application.get_throughput` 从精确旋转布局找首个匹配行，缺策略取 GA。缺布局后按节点数/卡数平均，`LinearNDInterpolator` 插值。 | 可能混合 plan，域外可返回 NaN。`num_cpus` 虽在签名出现，函数体未使用。 |
| 默认配置 | `simulator` 默认 8×8 GPU、每节点 96 CPU、1,600 GB、400/100 GB/s；Offload DeepSpeed 配置声明 stage 和设备。 | 默认请求、集群容量和 optimizer 机制分别保留，无实测 Host RAM 峰值。 |

[README.md](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/README.md) [applications.py:102](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/applications.py#L102-L130) [Figure7.md:12](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/artifact/72_micro_benckmarks/Figure7.md#L12-L30) [simulator.py:385](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/simulator.py#L385-L417) [ds_offload_gpt.json](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/benchmark/models/train_code/megatron/examples/gpt_with_pile/ds_offload_gpt.json)

## 严格缺失

539 条 placement 行和 37 条校准行合计 572 条有限正值，GPU 数观察到 1–64 的 18 个档。没有逐行 SKU 或实测速率字段的联合矩阵。README 的 A800 集群描述是 testbed 范围，不能给全部数据逐行填充 SKU。校准和 placement 表无 Host RAM 峰值、PCIe H2D/D2H、NUMA 或显存峰值的可连接列。可行 batch 阈值、`mem_strategy`、参赛 workload 请求均保留独立来源。[精确计数](DATASET_COUNTS.json) · [输入 SHA256](INPUT_HASHES.json)
