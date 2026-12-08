# HERA H2.5 真实训练测量

使用 RTX 3060 Laptop GPU 6 GiB、Windows WDDM、PyTorch 2.7.1+cu118。两种 CNN 的最小训练均通过，参数实际更新，allocated 显存峰值分别为 190.3 MiB（ResNet18）和 68.2 MiB（MobileNetV2）。正式 CNN 采了 12 个配置，每个三次，共 36 个成功重复；每重复统计十个完整 optimizer steps。以下时间列先在每次求稳态均值或 P95，再在三个重复中取中位数。CPU 秒为十步实测。RSS、commit 和 VRAM 使用不同的计量边界。

| 配置 | step mean ms | step P95 ms | CPU s / 十步 | 进程树 RSS MiB | Job commit MiB | VRAM allocated MiB | H2D ms/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet-base | 48.85 | 52.20 | 0.484 | 799.1 | 1993.7 | 267.8 | 0.70 |
| resnet-micro8 | 85.41 | 98.26 | 0.828 | 794.5 | 1940.0 | 208.0 | 1.23 |
| resnet-worker1 | 51.41 | 54.88 | 0.547 | 1129.8 | 3006.1 | 267.8 | 1.11 |
| resnet-pinned | 52.36 | 58.63 | 1.078 | 799.8 | 1992.1 | 267.8 | 0.43 |
| resnet-cpu10 | 50.28 | 58.17 | 0.484 | 799.2 | 1995.1 | 267.8 | 0.70 |
| resnet-ram3g | 48.90 | 53.35 | 0.500 | 799.0 | 1992.3 | 267.8 | 0.67 |
| mobile-base | 95.08 | 111.14 | 0.906 | 774.0 | 1834.8 | 142.2 | 0.69 |
| mobile-micro8 | 195.39 | 205.11 | 1.750 | 774.5 | 1784.8 | 93.4 | 1.30 |
| mobile-worker1 | 99.70 | 106.02 | 0.969 | 1104.2 | 2846.0 | 142.2 | 1.21 |
| mobile-pinned | 98.99 | 114.83 | 1.859 | 775.0 | 1838.2 | 142.2 | 0.51 |
| mobile-cpu10 | 97.99 | 106.52 | 0.953 | 774.5 | 1835.7 | 142.2 | 0.80 |
| mobile-ram3g | 93.64 | 107.24 | 0.938 | 774.3 | 1836.9 | 142.2 | 0.64 |

- **模型差异。** 对照配置的 MobileNetV2 每十步使用 0.906 CPU 秒，ResNet18 为 0.484 秒；MobileNetV2 的进程树 RSS 和 Job commit 峰值略低。加入一个 DataLoader worker 后，两者的进程树 RSS 分别增加约 330 MiB，Job commit 均增加约 1 GiB。该短输入管线未观察到平均步时间下降。
- **Microbatch。** global batch 始终为 32。ResNet18 将 microbatch 16 降至 8，观察到 allocated 峰值 **267.8 → 208.0 MiB**，每步 **48.85 → 85.41 ms**。MobileNetV2 是 **142.2 → 93.4 MiB** 和 **95.08 → 195.39 ms**。
- **Pin memory。** 两种模型均验证了单个输入微批的 196,736 pinned bytes。H2D 事件时间分别为 **0.70 → 0.43 ms**、**0.69 → 0.51 ms**；总体每步时间中位数未下降。运行时及进程树 pinned 总量无可信观察。
- **单独限额。** 40% → 10% 的 job CPU hard cap 已回读，两个模型的稳态步均值分别由 48.85 → 50.28 ms、95.08 → 97.99 ms。这是三重复短训练，Windows throttling 计数为 UNKNOWN，无法把这些差异全部归因于节流。4 → 3 GiB 主机 commit cap 的峰值仍低于上限，单跑没有验证紧张内存下的时延变化。

真实模型测量限定为这台机器、这张显卡、固定 CIFAR train 子集和 PyTorch 编译配置。对照训练中的显存 allocated 与 reserved、设备 busy、GPU stream、warmup、配额单位与重复范围均在逐组及原始数据中。 [训练矩阵和命令](REAL_WORKLOAD_MATRIX.md) · [测量汇总](../../../../experiments/hera/h2_5/results/profile-summary/training_summary.json) · [原始文件](../../../../experiments/hera/h2_5/results/)

## 小型 Transformer 补充

两种 CNN 完整采集后执行 Transformer 最小测试及三个正式配置，各三重复。序列输入由固定规则生成，原始记录的设备时间与资源水位均来自真实 CUDA 训练。三个正式配置的 global batch 为 32，画像身份与 CIFAR-10 完全独立。

| 配置 | 每步均值中位数 ms | allocated 峰值 MiB | 进程树 RSS MiB |
| --- | ---: | ---: | ---: |
| transformer-base | 36.12 | 21.69 | 737.2 |
| transformer-micro8 | 68.50 | 19.98 | 737.2 |
| transformer-loader | 37.26 | 21.69 | 1068.3 |

`transformer-loader` 同时改了 worker、pin、CPU 和 Host RAM 控制，用于验证多维计划的表示和测量，不能从与 Base 的差值分离单个因素。CPU 数值校验还验证了两种 CNN 对同一 batch 8 使用整批和两次 microbatch 4 的 SGD 更新，最大参数差分别为 1.49e−8 和 8.73e−11。 [Transformer 原始画像](../../../../experiments/hera/h2_5/results/solo-transformer/profiles.jsonl.gz) · [批次语义校验](../../../../experiments/hera/h2_5/results/batch_semantics_check.json)
