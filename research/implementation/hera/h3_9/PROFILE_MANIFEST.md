# 冻结画像与来源

共同协议仅消费执行菜单中明确标出的时间。三种模型均核查 Arena 官方 `optimal` 与同 SKU、同模型、同 batch、同单节点形态的原始标量是否相等。GPU 名为 Arena 档位 `a100`、`v100`。特定 DP/TP/PP 和微批次在标量中为 UNKNOWN。每一行的工作量是一条 Arena 原生迭代映射成一个统一模拟工作单位。GPU 间没有复用或插值。

| 模型全局 batch | A100 单卡 / 双卡，秒 | V100 单卡 / 双卡，秒 |
| --- | ---: | ---: |
| MoE-690M / 256 | 3.769 / 2.069 | 8.057 / 4.453 |
| BERT-760M / 128 | 6.575 / 3.439 | 13.292 / 6.991 |
| Wide ResNet-500M / 256 | 13.685 / 7.771 | 18.824 / 10.718 |

- **PUBLIC_MEASURED**。上述 Arena 原始公开标量。共同 wide-2gpu 使用其对应的原始步时。原始文件哈希、查询键、计时与派生 samples/s 逐项归档。原文件没有足够的 CPU、Host RAM 和 VRAM 认证需求。
- **MEASURED**。H2.6/H3.5 的逐真实 GPU、batch、重复身份可在 H3.7 核对。三个 solo 配对比约 1.010、1.353、1.449，均测于 RTX 3060 Laptop。它们支持存在 CPU 敏感性差异，未成为 A100/V100 的速度或 CPU/内存额度。H3.4、H3.6、H3.7、H3.8 合同和冻结根源的哈希单独登记。
- **SYNTHETIC**。统一参考的 CPU/RAM/VRAM 请求和集群容量用于仿真。lean-1gpu 的步时使用同模型同 SKU 单卡原始时长乘以预先冻结的 1.05、1.20、1.40。它们声明的是模型负载条件，真实 MoE、BERT 或 Wide ResNet 的 CPU 响应未测。B 的同卡数 RAM 改档属于合成容量合同。
- **PUBLIC_MEASURED，独立审计**。Rubick 原始 BERT 样例是 `ga,11,0.440747…`，其确切 GPU SKU 和 batch 没有从该行核实。Sia CIFAR-10 Azure 样例的 local batch 为 32，step time 为 0.092738 s，另有 sync time。其训练语义不同。两项保留样例、提交和哈希，未进入共同曲线。
- **PUBLIC_ESTIMATED，独立审计**。Synergy 的固定提交样例来自 `bert_1.update_stats`，原生 batch 为 20，默认 iter_time 为 0.011 s，首行写入归一化吞吐系数 1。它是该模拟器的配置输入，单行未建立可匹配的 SKU 与训练身份。 [Synergy 官方 artifact 说明](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/ae-readme.md) · [固定画像代码](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/models/bert_1.py)
- **MODEL_PREDICTED，独立审计**。Rubick R0 记录拟合性能查询。保留其来源和哈希，该拟合网格无需被 HERA 或共同基线当作真实执行值。

不同来源的档位并未拼接。每个 HERA、Arena 和 Rubick 共同输入引用同一 Plan ID、设备档位、计时和模拟硬资源需求。独立上游原生运行引用各自公开画像。
[逐配置清单](../../../../experiments/hera/h3_9/inputs/profile_catalog.json) · [来源证据和哈希](../../../../experiments/hera/h3_9/inputs/source_evidence.json)
