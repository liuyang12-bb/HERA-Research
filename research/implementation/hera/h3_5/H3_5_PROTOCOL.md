# HERA H3.5 采集协议与画像接口

## 冻结训练与资源控制

H3.5 固定 ResNet18 的 CIFAR stem、CIFAR-10 首个 train 成员的顺序样本、H2.6 的 Pillow bicubic/blur/Lanczos 预处理和两条预取线程。global batch 为 32，microbatch 为 16，累积两次。使用 FP32、固定 BatchNorm 运行统计和 SGD。3 对重复种子为 26001 至 26003。每次 2 个预热优化步和 30 个稳态优化步。配对重复使用同一初始化和数据顺序。第二对倒转两个单跑的先后顺序。配额不参与数据排序或随机初始化。配对检查比较初始权重和第一批预处理后的张量 SHA256，并保留每步 loss。 [冻结设计](../../../../experiments/hera/h3_5/frozen.json)

Windows Job 父级采用 4000 个基点的 hard cap 和 6144 MiB commit 上限。每个训练子级使用 4096 MiB commit 上限。normal 请求 10000 个父级相对基点，cpu-lean 请求 5000 个父级相对基点。有已验证的未限额上层 CPU 域时，两档对应系统额度 4000 和 2000 个基点。本机启动进程继承了一个环境 Job。直接读取的上一层没有启用 CPU rate 控制，更高层的全局额度仍记为 UNKNOWN。原生父级和子级回读与测量的 CPU 秒各自保留。8 个逻辑 CPU affinity 实际回读。组内 Windows Job commit 约束的是 OS 记账，GPU allocator guard 单独为 1536 MiB。 [Windows 嵌套 Job CPU rate 定义](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)

资源保护沿用 H2.6。单跑与输入初始化保留 1280 MiB 可用内存，双卡组启动至少需要 2900 MiB 可用内存，896 MiB 为全程紧急停止线。组内 150 秒时限，硬停止和部分稳态记录均可归档。RAM 压力、本地 ballast 和人为缩小 memory limit 均未纳入该矩阵。输入管线原本只缓存有界微批，预取结果的张量体积小，线程不复制数据集，也无新的可计量 pinned 数据缓存。当前阶段只保留 CPU 主线。

单 GPU 执行 6 组配对 solo。双 GPU 入口要求两张独立 PCI 设备、GPU SKU 和显存容量一致、同一驱动、各自显存 guard 足够。每卡一个进程，按 UUID 绑定，在同一个已读回的父 Job 下等待同步屏障。单跑和共置采用相同父预算。双卡路径最多 3 个额外 pair 组。Windows 上的两进程控制探针使用真实 Job、启动屏障和 CPU 子进程校验成员归属，结果单独标记为 `CPU_CONTROL_FUNCTIONAL_TEST`。

## 计时、样本与导入规则

主要步时为稳态墙钟除以完整的 30 个优化步。每步等待 CUDA 事件完成，稳态结束同步 CUDA，计时覆盖输入等待。CUDA event 的训练区间和 H2D 只作分解。初始化、预热、稳态和退出均标时间。每个进程的 CPU 秒来自本地 Job 的稳态差分，含进程树。采样 CPU cores 是样本间隔速率，系统配额保持原生单位。进程树 RSS 会重复计数共享页。Windows 原生 Job commit 峰值从内核查询，范围为 Job 生命周期。父组分别保存 Job commit 峰值、各时刻可用内存、活跃进程计数与父 CPU 秒。NVML busy 是设备采样，单训进程的显存主要使用 PyTorch allocated/reserved 峰值。

导入器只接收通过测量 schema 和跨字段检查的 GPU 组，持有原始文件 SHA、冻结配置 SHA、主模型和输入绑定、精确 SKU/UUID、计划、软件版本、父子控制读回，以及每组重复统计。共享组保留两个实际完成时刻和重叠窗口。GPU 设备/进程显存、NUMA、Windows 节流、全集 pinned 内存等缺失量输出 UNKNOWN（JSON null）。CPU 配额、RSS 采样和 allocator 峰值各有独立语义，严格部署需求上界继续 UNKNOWN。 [观测 schema](../../../../experiments/hera/h3_5/observation.schema.json)

HERA 接入时只接受精确 CPU/GPU 画像绑定的 solo 条目。normal 和 cpu-lean 各有自己的 Plan ID，两者均为单 GPU 配置。严格准入口径保留原证据要求。模拟入口要求按画像和放置声明 CPU 毫核、RAM bytes、VRAM bytes 的经验预约及各自依据。示范使用实测的 CPU 秒/墙钟秒统计值建立模拟速率，用采样 RSS 和 CUDA allocator reserved 的观测值构造显式预约。该示范限定为单设备上的序列执行。共同接口中的 Arena-Crius 与 Rubick 投影目前各 GPU 数量只能映射一个计划，要接入这两个同 GPU 数量的配置，需扩展同形状计划枚举、原生配额表达及反馈。 [HERA 接入代码](../../../../experiments/hera/h3_5/adapter.py)

## 复现命令

在仓库根目录，用独立的 Python 3.13 CUDA 环境安装 PyTorch 2.7.1、torchvision 0.22.1（CUDA 11.8），以及设计所列 NumPy、Pillow、psutil 和 jsonschema。使用已备好的 CIFAR-10 二进制分片目录，或通过旧入口将核验过的 CIFAR-10 归档提取到新目录。采集会再次查验数据 SHA。 [PyTorch 固定版本安装表](https://pytorch.org/get-started/previous-versions/)

```powershell
$py = 'D:\科研启航\HERA-H3.5-runtime\.venv\Scripts\python.exe'
$data = 'D:\科研启航\HERA-H3.5-runtime\cifar'
$scratch = 'D:\科研启航\HERA-H3.5-runtime'
$out = Join-Path $scratch 'h35-repro'

& $py -B -m experiments.hera.h3_5.environment --cuda-check --data $data --out "$out\cuda_environment.json"
& $py -B -m experiments.hera.h3_5.historical --out "$out\historical_h2_6.json"
& $py -B -m experiments.hera.h3_5.collect --control-probe --out $out --scratch $scratch
& $py -B -m experiments.hera.h3_5.collect --data $data --out $out --scratch $scratch
& $py -B -m experiments.hera.h3_5.profiles --raw "$out\raw" --out "$out\profiles.json"
& $py -B -m experiments.hera.h3_5.replay --profiles "$out\profiles.json" --out "$out\replay.json"
```

最后一条需要已验证的 normal/lean 单跑画像。无可用 GPU 时，环境探测、离线历史重算、控制探针、schema 校验和 CPU-only 测试仍可独立运行。
