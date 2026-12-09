# HERA H3.5 低 Host 资源训练画像

**保留 cpu-lean 作为下一阶段的真实 CPU 配置候选。** 在同一父级 Windows Job、同一 RTX 3060 Laptop GPU 和同一 ResNet18/CIFAR-10 训练绑定下，cpu-lean 以 normal 一半的子级 CPU 配额完成了全部三次单跑。30 步稳态时间的配对倍率中位数为 **1.010**，范围 **1.006–1.043**。实际进程树 CPU 时间与 normal 接近。双物理 GPU 共置未测，`alpha_pair` 保持 UNKNOWN。

## 环境与输入

当前环境为 Windows 11、Python 3.13.9、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、CUDA 11.8 和 cuDNN 9.1.0。GPU 只有一张 NVIDIA GeForce RTX 3060 Laptop GPU（6 GiB，UUID `GPU-ff06d2cc-32c6-6374-e6c7-1ba1ebd029f8`，驱动 546.30 WDDM）。实测 CUDA 标量计算与设备 UUID 核对均通过。探测时设备级可用显存 6010 MiB，探针建立 CUDA 上下文后可用 5118 MiB。系统报告 16 个逻辑 CPU，每个训练进程回读 affinity 0–7。Host RAM 总可见量约 13.69 GiB，探测时可用约 2.98 GiB。六组稳态采样的最低可用量为 2195.64 MiB，均在已冻结的保护线以上。

复用了本机 CIFAR-10 二进制归档。分片 SHA256 `cee916563c9f80d84e3cc88e17fdc0941787f1244f00a67874d45b261883ada5` 与 H2.6 完全一致。当前 CPU 测试环境没有所需 CUDA 包，在 D 盘独立目录恢复了固定版本。PyTorch wheel 以官方索引 SHA256 校验。文件锁依赖版本与 H2.6 的归档不同，实际包版本全部另记。 [环境记录](results/cuda_environment.json) · [运行时来源](results/runtime_setup.json) · [冻结设计](../../../../experiments/hera/h3_5/frozen.json)

## 历史复核

直接验证 H2.6 压缩画像的 SHA256，再重算 ResNet18、两条预取线程、20% 与 40% 档位的五个同种子配对。40% 档位的平均步时中位数为 **243.98 ms**，20% 为 **247.74 ms**。7 步稳态墙钟的配对倍率中位数为 **1.015**。两档 CPU 时间中位数分别为 **3.70** 和 **3.75 CPU·秒**。历史证据用于选候选。H3.5 使用 30 步稳态窗口、固定 deterministic cuDNN 和明确的父子控制层级，各自统计。 [H2.6 复核数据](results/historical_h2_6.json) · [原 CPU 敏感性报告](../h2_6/CPU_SENSITIVITY_REPORT.md) · [原资源需求校准](../h2_6/RESOURCE_DEMAND_CALIBRATION.md)

## 新测单跑

两档都执行相同的 2 步预热和 30 步稳态。global/microbatch 为 32/16，累积两次。3 对重复的初始状态、第一全局批预处理张量哈希和样本数量完全匹配，实测 loss 序列逐步一致。每个进程实际消费 1024 个样本，含预热。稳态同步 CUDA，墙钟包含输入等待。各阶段、每步 CUDA event、进程树及系统内存采样均保留。6 组均完成，无安全中止。

| 观测项 | normal | cpu-lean |
| --- | ---: | ---: |
| Windows 父级 CPU 回读 | 4000 基点 | 4000 基点 |
| Windows 子级 CPU 请求 / 回读 | 10000 / 10000 | 5000 / 5000 |
| 稳态 30 步墙钟中位数 | 13.77 秒 | 13.91 秒 |
| 稳态平均步时中位数 | 459.05 ms | 463.70 ms |
| 每次逐步 P50 / P95 的跨重复中位数 | 457.21 / 520.26 ms | 465.01 / 511.61 ms |
| 每步数据等待中位数 | 357.10 ms | 363.59 ms |
| 进程树稳态 CPU 时间中位数 | 26.48 CPU·秒 | 26.50 CPU·秒 |
| CPU 秒 / 墙钟秒中位数 | 1.923 | 1.905 |
| 进程树 RSS 峰值中位数 | 840.77 MiB | 840.20 MiB |
| 训练子 Job commit 峰值中位数 | 1652.88 MiB | 1653.36 MiB |
| 父 Job commit 峰值中位数 | 1700.18 MiB | 1700.36 MiB |
| CUDA allocated / reserved 峰值中位数 | 313.77 / 320.00 MiB | 313.77 / 320.00 MiB |

父级 Windows Job 管理启动器和训练子进程。创建父级前，上一级环境 Job 的直接 CPU rate 查询返回 flags 0，完整外层控制链未验证，系统绝对配额记为 UNKNOWN。表中的子级基点属于同一父级，不能换算成独占核数。CPU 时间实际基本持平，内存也没有形成可归因的下降。当前两条预取线程共享文件映射数据，管线只保留有界微批。一个微批的 FP32 像素约 192 KiB。当前未冻结有充分实现依据的 RAM lean。 [原始测量和控制记录](results/raw) · [导入画像与配对结果](results/profiles.json) · [Windows Job CPU 定义](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)

## 共置与收益边界

| 重复种子 | normal 稳态秒 | cpu-lean 稳态秒 | alpha_solo |
| ---: | ---: | ---: | ---: |
| 26001 | 13.294 | 13.867 | 1.0431 |
| 26002 | 13.841 | 13.922 | 1.0059 |
| 26003 | 13.772 | 13.911 | 1.0101 |

只观测到单卡，未生成双 GPU pair 记录。两进程 CPU 功能探针验证了父 Job 成员资格、子 Job 覆盖派生进程、两种子级实际回读及共用屏障。CPU 探针独立归档。

在 H3.4 的等长作业、4+4+4 对 8+4 批次结构下，理论条件为 `alpha_pair < 1.5`。如果假设共置对两份 lean 作业施加相同的乘法延迟，使用本次 solo 中位倍率，附加乘数需小于约 **1.485**。实际共置延迟和父级内存占用仍是未知量。下一次最小测量是在两张可比较的独立 GPU 上，以同一父级预算运行三组 lean pair，记录两个各自完成时刻、重叠窗口及父 Job 的真实 CPU 与 commit 峰值。 [两进程控制测试](results/control_probe.json) · [H3.4 批次机制](../h3_4/H3_4_REPORT.md)

## HERA 画像接入与校验

normal 和 cpu-lean 绑定同一 workload、GPU 配置和放置，保留两个独立的真实 Plan ID。严格准入核查中，CPU、Host RAM 和 VRAM 的可部署需求上界均为 UNKNOWN，硬门保持原逻辑。另做两作业单 GPU 模拟示范。用明确的经验预约接入两条实测步时，`no-fragmentation` 为两份作业均选取 normal 并串行运行，27.54 模拟秒完成并释放资源。该示范验证了同 GPU 数量、不同 CPU 计划的接入路径。

当前 Arena/Rubick 共享适配按 GPU 数量投影一个计划。同卡数多 CPU 控制档需要显式扩展接口。RTX 3060 上 ResNet18 的画像在本阶段独立使用。BERT/V100 仍属于 H3.4。 [单卡接入与明确预约假设](results/replay.json) · [协议、复现命令与接口边界](H3_5_PROTOCOL.md)

CPU-only 测试 233 项通过、1 项跳过。跳过项为千作业压力测试。6 组实际训练画像、历史复核、冻结配置、控制探针和单卡模拟已归档。 [测试日志](results/TEST_RUN.log) · [校验清单](results/SHA256SUMS.txt)
