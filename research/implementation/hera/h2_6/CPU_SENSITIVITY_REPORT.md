# HERA H2.6 CPU 配额敏感性

两种真实 PyTorch 模型使用同一 RTX 3060 Laptop GPU 和 CIFAR-10 原始第一个 train member，global/microbatch 为 32/16，累积两次，FP32 SGD，固定 BatchNorm 运行统计。为观察输入管线的 CPU 响应，各配置使用相同的 bicubic 放大、Gaussian blur、Lanczos 缩回流程，模型仍训练真实 CIFAR-10 样本。

主对照每模型、每配额各五个独立进程，配额为 10%、20%、40%、80%。模型与训练计划用相同的样本顺序和配对随机种子。主对照使用两条有界预取线程；补充对照在两个配额端点关闭预取线程，用来区分单线程输入与并行输入的响应。线程型 worker 与 H2.5 的多进程 PyTorch DataLoader 有不同的资源语义。每进程先预热两步，随后采七步。8 个逻辑 CPU affinity、4 GiB Job commit 限额和 1.5 GiB CUDA allocator guard 保持固定。

Windows CPU hard cap 取实际回读的 cycles/10000。采样 cores 是观察到的进程树 CPU 秒除以采样墙钟秒，既不表示独占核数，也不用于反推原生 cap。Windows 节流次数与节流时长均为 UNKNOWN。DataLoader 等待取请求下一微批到张量就绪的墙钟；GPU stream 是 CUDA event 时间，设备 busy 取 NVML 样本。 [Windows CPU rate 口径](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)

## 实测结果

60/60 次完成。下表每格为同一配置五个独立进程的中位数。步时 P95 先在每次七步内取最近秩，再跨重复取中位数。CPU 秒为稳态窗口进程累计量，采样峰值保留访问粒度。样本少，表中 P95 只描述这些测量。

| 模型 | 预取线程 | 配额 | 平均步时 ms | 步时 P50/P95 ms | 加载等待 ms/步 | CPU 秒 | 采样峰值 cores | GPU busy % | GPU stream ms/步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 2 | 10% | 335.16 | 361.82 / 429.38 | 251.62 | 3.81 | 2.58 | 13.21 | 81.64 |
| ResNet18 | 2 | 20% | 247.74 | 258.92 / 273.99 | 184.96 | 3.75 | 2.55 | 18.63 | 60.59 |
| ResNet18 | 2 | 40% | 243.98 | 252.75 / 262.15 | 183.13 | 3.70 | 2.77 | 18.69 | 59.43 |
| ResNet18 | 2 | 80% | 237.59 | 248.98 / 260.22 | 179.55 | 3.64 | 2.59 | 19.07 | 57.99 |
| MobileNetV2 | 2 | 10% | 350.86 | 394.75 / 450.72 | 152.32 | 4.00 | 2.81 | 7.00 | 195.36 |
| MobileNetV2 | 2 | 20% | 242.18 | 249.60 / 265.90 | 125.03 | 3.98 | 2.98 | 11.03 | 116.38 |
| MobileNetV2 | 2 | 40% | 240.78 | 245.58 / 260.76 | 122.20 | 3.83 | 2.78 | 10.97 | 115.03 |
| MobileNetV2 | 2 | 80% | 244.55 | 248.04 / 272.40 | 124.66 | 4.00 | 3.04 | 11.03 | 117.14 |
| ResNet18 | 0 | 10% | 501.83 | 501.00 / 519.48 | 446.36 | 3.58 | 1.27 | 9.32 | 54.90 |
| ResNet18 | 0 | 80% | 501.10 | 500.29 / 531.93 | 447.80 | 3.52 | 1.48 | 9.45 | 54.64 |
| MobileNetV2 | 0 | 10% | 553.75 | 551.42 / 581.77 | 444.77 | 3.88 | 1.29 | 4.92 | 105.21 |
| MobileNetV2 | 0 | 80% | 546.94 | 549.14 / 557.53 | 440.97 | 3.86 | 1.28 | 4.94 | 102.77 |

两条预取线程下，10%→20% 的五个配对均缩短。ResNet18 每步配对差中位数 −92.20 ms（范围 −98.09 至 −71.19），MobileNetV2 为 −103.07 ms（−122.00 至 −86.53）。两者在 20% 以上收益变缓，ResNet18 的配置中位数仍从 247.74 缓降至 237.59 ms，MobileNetV2 在 240.78–244.55 ms 间波动。这个输入管线在约 20% 的档位进入收益递减区间，实验档位不足以确定连续的饱和阈值。

关闭预取后，10%→80% 的配对差跨过零。MobileNetV2 中位数 −4.88 ms（−23.38 至 +7.06），ResNet18 +6.43 ms（−13.62 至 +7.23）。在最低 10% 档位开启两个 worker，ResNet18 和 MobileNetV2 的配对差中位数分别为 −167.19 和 −207.25 ms。就这两种计划而言，受限时保留预取、优先验证 20% CPU 配额，比关闭预取释放线程更符合观察到的延迟目标。CUDA event 区间包含实际调度和供给波动，多个阶段可以重叠，不能把所有列直接相加解释步时。

[全指标重复统计](../../../../experiments/hera/h2_6/results/calibration/condition_stats.json) · [同种子配对差](../../../../experiments/hera/h2_6/results/calibration/matched_contrasts.json) · [逐步存档](../../../../experiments/hera/h2_6/results/A/calibration.jsonl.gz) · [尝试日志](../../../../experiments/hera/h2_6/results/A/run_logs.jsonl)
