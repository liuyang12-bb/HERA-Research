# HERA H2.5 单 GPU 共置校准

比较 `resnet-worker1` 和 `mobile-micro8` 的三组匹配重复。每组使用同一张 RTX 3060 Laptop GPU、相同 CPU affinity、单独进程的原 CPU/RAM 控制参数、相同随机种子和十步训练。ResNet 使用 microbatch 16 和一个 DataLoader 子进程；MobileNetV2 使用 microbatch 8 和零 worker。预热后通过屏障开始计时。GPU 在同一物理设备时间复用，属于单机干扰测量。三组 5 GiB 父 Job commit cap 的峰值均为约 4,834–4,841 MiB。

| 重复 | ResNet 单跑 → 共置 秒 | MobileNet 单跑 → 共置 秒 | 单跑顺序和 → 共置 makespan 秒 | 实际重叠秒 | 父 Job commit 峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.527 → 0.801 | 1.964 → 2.035 | 2.490 → 2.035 | 0.801 | 4840.5 |
| 2 | 0.516 → 0.759 | 1.902 → 2.143 | 2.418 → 2.143 | 0.759 | 4834.2 |
| 3 | 0.488 → 0.781 | 1.957 → 2.050 | 2.445 → 2.050 | 0.781 | 4840.4 |

共置时两个作业的稳态墙钟都增加。中位数由 ResNet **0.516 → 0.781 秒**、MobileNet **1.957 → 2.050 秒**，但两者的完整稳态 makespan 中位数由单跑时长之和 **2.445 秒**降到 **2.050 秒**。ResNet 的 CPU 时间中位数由 0.547 到 0.797 CPU 秒，MobileNetV2 由 1.750 到 1.781 CPU 秒；对应显存 allocated 峰值约 267.8 和 93.4 MiB。两类作业在同时使用同一设备及 host 域时都有个体时延变化，当前对照未单独分离 GPU 复用、CPU 共享与内存限制各自的影响。

## Host RAM 限额边界

以相同组合、种子和控制，仅将父 Job commit limit 从 5,120 改为预先冻结的 4,320 MiB，再执行一次。父 Job 查询记录的峰值为 **4,374 MiB**。ResNet 暖机阶段报 CUDA out of memory，另一作业在同组失败后被收回，两者均没有成功重复。保留错误及实际回读。该上下文表明压低共享 commit 预算伴随运行失败；CUDA 的错误不能区分物理显存、WDDM 的 host-backed 分配和 Windows commit 失败各自的贡献，无法在这一档报告步时延。

## 采集故障与处置

第一轮和同配置复试各保留三个失败配对的原始日志。系统不允许把已创建的两个训练进程重新附加到同一父 Job，失败发生在实际训练之前。最终使用独立启动进程先附加父 Job，两名 trainer 从其继承，再各自回读子 Job 的控制。成功配对与前两轮失败分开存档。

[配对统计与逐作业原口径](../../../../experiments/hera/h2_5/results/profile-summary/concurrency_summary.json) · [成功共置原始日志](../../../../experiments/hera/h2_5/results/cohost-cnn-inherited/run_logs.jsonl) · [4,320 MiB 对照日志](../../../../experiments/hera/h2_5/results/cohost-ram-probe/run_logs.jsonl) · [首次失败日志](../../../../experiments/hera/h2_5/results/cohost-cnn/run_logs.jsonl)
