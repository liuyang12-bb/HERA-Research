# H3.1 共同画像与逐字段来源

H3.1 使用 Arena 固定提交 `87b09e9109158e351803a940ef089b75d581485a` 的发布 `optimal` 表。导入器用完整键读取发布 pickle，并与同提交的 V100 原始模型 pickle 逐项核对。导入范围只有下列四行。缺失、非有限、非正时延及原始／聚合冲突会阻止该形状进入目录。运行中没有按名字相似度、跨 batch、跨硬件或跨框架查找替代画像。[官方画像说明](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/README.md#L159) · [既有画像审计](../../../audit/arena/phase_a0_2/AP_PROFILE_INVENTORY.md)

| Arena 模型键 | Global batch | GPU 与布局 | 原始键 | 发布步时 (s) |
| --- | ---: | --- | --- | ---: |
| `bert_760M_128` | 128 | V100 ×1，同节点 | `1_v100_1_n_1_d` | 13.292383 |
| `bert_760M_128` | 128 | V100 ×2，同节点 | `1_v100_1_n_2_d` | 6.990918 |
| `wide_resnet_500M_256` | 256 | V100 ×1，同节点 | `1_v100_1_n_1_d` | 18.824482 |
| `wide_resnet_500M_256` | 256 | V100 ×2，同节点 | `1_v100_1_n_2_d` | 10.718208 |

原始与发布库均提供 Alpa 的 `optimal` 标量格式。这四个值保留 `SOURCE_REPORTED_OPTIMAL` 标签。逐条启动命令、精度、PP/DP/TP、microbatch、累积、ZeRO、offload 和 checkpoint 模式保持 UNKNOWN。JAX/Alpa 是官方文档描述的画像工作流。共同执行约定将一条模型的 Arena iteration 映射成一次模拟 optimizer-step 计数。这样可固定各策略的工作量及批量。Rubick 和 Arena 查询同一行时用 `global_batch / step_time_s` 换算 samples/s，执行器直接用原始秒值。该计数约定保留训练吞吐语义；世界规模、权重、数值精度和实际更新行为没有重新校准。

## 仿真容量与需求

冻结配置在调度实验前写定。以每节点卡数 `g` 为变量，BERT 的模型需求为 `1000 + 2000g` millicores、`4 + 5g` GiB Host RAM、每 GPU 9 GiB VRAM。Wide ResNet 为 `1000 + 2500g` millicores、`5 + 7g` GiB Host RAM、每 GPU 10 GiB VRAM。逐节点 CPU 和 RAM 分摊至本节点训练进程，准入时按节点加总，GiB 按 `2^30` 转 bytes。它们是 `PROJECT_MODEL_ESTIMATE`，仅在当前仿真合同中作为确定上界。四台节点各有两个 V100 插槽、每 GPU 16 GiB 的合成容量。节点间网络、NUMA 和 PCIe 的部署证据为 UNKNOWN，本轮执行合同为单节点放置，未设置跨域资源需求。

HERA 完整菜单另外包含每类模型的一张卡 `lean-simulated`。该条目维持相同训练计数与 global batch，假设 CPU 1,500m、Host RAM 5 GiB，步时为对应公开单卡时延的 1.25 倍，VRAM 沿用相同模型合同。它是显式 `SYNTHETIC_ASSUMPTION`，没有映射到实际 offload 或 checkpoint 配置，也没有使用 Rubick 或 H2.6 的性能或资源测量值。[冻结公式与参数](../../../../experiments/hera/h3_1/profile_manifest.json)

## 视图及证据追踪

`SharedProfileProvider` 只绑定稳定 plan ID、配置指纹、执行模板、精确查询键和逐字段来源。字段记录仓库、固定提交或本项目合同文件 SHA256、文件、记录键、原值、单位、公式与适用条件。来源枚举分别支持源实测、源模型预测、源发布 optimal、项目估计、合成假设和 UNKNOWN。原始布局键参与身份计算，未知并行度作为空值写入 HERA 的 opaque 计划字段。

共同视图同时声明 `allowed_execution_plan_ids` 和 `allowed_prediction_plan_ids`，两者都是四条公开形状。HERA 需求探针用同一个受限目录，每个模型各固定一个需求标签。两种 native 适配的接口哨兵位于其矩阵或查询接口层，无法作为共享计划执行。HERA 完整视图的两个集合都包含六条记录。视图版本和内容散列随逐例结果归档。[解析后的逐字段证据与实际资源量](results/effective_profiles.json) · [共享查询代码](../../../../benchmark/shared_profiles.py)
