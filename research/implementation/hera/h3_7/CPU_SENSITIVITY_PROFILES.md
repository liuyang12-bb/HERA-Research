# CPU 敏感性画像和证据范围

`alpha_cpu = T_lean / T_normal`。每档取独立进程重复的稳态平均步时中位数。同种子先求比值的分布另存。固定 ResNet18 或 MobileNetV2 模型、训练语义、CIFAR-10 成员与 GPU，逐个工作负载比较两个原生限额。低、中、高是本样本的相对标签，H2.6 中、高两组的成对倍率区间有交叠。

| 相对类型和来源 | Windows cap normal → lean，原生 basis points | 步时 normal → lean | α | 各档重复 | 同种子倍率中位数与范围 |
| --- | --- | --- | ---: | ---: | --- |
| 低，H3.5 ResNet18 | 10000 → 5000，嵌套训练父 Job 相对份额 | 459.051 → 463.695 ms | 1.0101 | 3 | 1.0101，1.0059–1.0431 |
| 中，H2.6 ResNet18 | 2000 → 1000，单作业 Windows Job | 247.744 → 335.161 ms | 1.3529 | 5 | 1.3725，1.2799–1.4283 |
| 高，H2.6 MobileNetV2 | 2000 → 1000，单作业 Windows Job | 242.182 → 350.864 ms | 1.4488 | 5 | 1.4275，1.3370–1.5096 |

| 类型 | 稳态 CPU 秒 normal → lean | 进程树 RSS 峰值中位数 MiB | Job commit 峰值中位数 MiB |
| --- | ---: | ---: | ---: |
| 低，30 实测步 | 26.484 → 26.500 | 840.77 → 840.20 | 1652.88 → 1653.36 |
| 中，7 实测步 | 3.750 → 3.813 | 835.86 → 833.73 | 2009.46 → 2009.66 |
| 高，7 实测步 | 3.984 → 4.000 | 814.66 → 814.09 | 1888.07 → 1887.97 |

原始配置均读取实测的 Windows cap，记录进程树／Job 稳态 CPU 秒和每墙钟秒用量。Windows 节流计数与时间为 UNKNOWN。全部训练使用全局批次 32、microbatch 16、两次梯度累积、FP32 SGD、两个预取线程和相同的 CIFAR-10 训练集首成员。Pillow 管线从 mmap 读取，bicubic 放大到 448×448、Gaussian blur 1.25、Lanczos 缩回，一个 microbatch 的线程队列。它没有 PyTorch DataLoader 的 `prefetch_factor`，因此另存已验证的队列深度。输入 pin 关闭，运行时 pinned 总量 UNKNOWN。两阶段的源测量分别绑定自己的工作负载 ID、软件版本、计划 ID、GPU 型号及 UUID、放置和 repeat，未合并两个 ResNet18 的绝对步时。 [H2.5 训练证据](../h2_5/TRAINING_MEASUREMENT_REPORT.md) · [H2.6 CPU 敏感性](../h2_6/CPU_SENSITIVITY_REPORT.md) · [H2.6 需求校准](../h2_6/RESOURCE_DEMAND_CALIBRATION.md) · [H3.5 源画像](../h3_5/results/profiles.json)

H2.5 的较轻输入管线在 40%→10% 严格 CPU 对照中效应较小，Transformer 的 loader 配置同时改变多种控制。它们用于历史交叉核对，未进入调度矩阵。H2.6 引用 A 的两条预取线程、20%→10% 各五个重复，逐条校验了训练与 GPU 绑定、观察值、计划、配对随机种子及源哈希。B 的内存限额数据和 C 的单 GPU 干扰数据没有进入单跑步时。H3.5 低敏感画像的三个重复同样按原始文件哈希检查。H2.6 步时来自 7 步短窗口，复制到 30 个模拟步属于工作量投影。它与 H3.5 的 30 步墙钟均值仍是各自测量口径。 [导入后的画像、重复 ID 和哈希](results/source_profiles.json)

回放使用 H3.6 合同在每节点创建独立父域，容量 10000，normal 和 lean 各预约 10000、5000，单位均为 `parent_cpu_budget_basis_points`。这是假定的不可超卖策略。原生 cap 的数值与单位原样保留，H2.6 的 Job 控制和 H3.5 的层级控制各有自己的范围，均未换算成毫核。物理 CPU、RAM、VRAM 采用另列的模拟合同。GPU 身份使用同 SKU 的虚拟 ID，真实 UUID 只用于溯源。H2.5/H2.6/H3.5 经过审计的步时来自真实训练。没有选用公开性能查表点或合成步时，父域容量、部署资源需求、固定步时转移和无额外共置降速均标为仿真假设。严格部署需求上界和双 GPU 性能仍为 UNKNOWN。 [生效计划映射](results/effective_config.json) · [GPU 环境记录](results/environment.json)
