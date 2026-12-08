# HERA H2.6 主机内存压力

固定 ResNet18、同一 GPU、32/16 batch、两条预取线程、CPU hard cap 40% 和 allocator guard 1.5 GiB。五档 0、64、128、224、352 MiB 在 2,432 MiB Job commit 限额下，各做三个匹配重复。冻结档位之前的 Windows 主机可用内存约 2.1 GiB；设置了 1,280 MiB 可用内存预留。分配前要求可用内存覆盖预留和请求；触页后及测量中仍检查预留。预留不足时硬停止，并保留未完成尝试。

匿名工作区映射分配后，对每个 OS 页写一个非零字节，保持映射到稳态测量结束，分别计量映射申请耗时、触页耗时、实际写页计数、触页后进程 RSS 增量及训练期工作集。没有固定这些页面的驻留状态。结果区分 trainer working set、进程树 RSS、Job commit 峰值和显式 pinned 输入。Windows Job 页错误计数包括软错与硬错，稳态段累计差值无法单独证明发生换页。系统可用物理 bytes 是压力观测，缺少 PSI 与训练进程细粒度 GPU idle 计数。在失败样本中保留 CUDA 错误原文，CUDA OOM 本身不区分物理 VRAM、WDDM 资源或主机 commit 边界。

## 实测结果

下表是成功重复的中位数。Windows trainer RSS 与这里采样的 trainer working set 使用同一物理驻留口径；进程树 RSS 在该组没有额外 DataLoader 进程，测值与 trainer 工作集相同。Job commit 是独立记账读数。显式 pinned 输入为 0，系统与 CUDA 总 pinned memory、NUMA 和每作业 GPU idle 均为 UNKNOWN。

| 实际触页档位 MiB | 完成 / 尝试 | 工作集峰值 MiB | Job commit 峰值 MiB | 稳态最低可用 MiB | 窗口页错误 | 映射 / 触页 ms | Loader 等待 ms/步 | 平均步时 ms | 步时 P50 / P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 / 3 | 836.23 | 2011.49 | 1542.87 | 5037 | 0 / 0 | 179.74 | 236.77 | 250.03 / 255.75 |
| 64 | 3 / 3 | 899.51 | 2010.97 | 1488.73 | 4935 | 0.06 / 34.29 | 176.95 | 233.60 | 241.48 / 250.28 |
| 128 | 3 / 3 | 959.63 | 2010.76 | 1478.34 | 4984 | 0.04 / 67.07 | 173.34 | 231.23 | 245.37 / 249.14 |
| 224 | 2 / 3 | 1059.05 | 2011.05 | 1338.87 | 4926.5 | 0.04 / 118.78 | 177.14 | 233.92 | 241.90 / 248.54 |
| 352 | 0 / 3 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |

64、128 和 224 MiB 的操作系统触页后 RSS 增量中位数分别是 64.02、128.04、224.06 MiB。工作集上升和可用 RAM 降低是直接观测。Job commit 读数在约 2,011 MiB 附近，故不能用它替代物理 RAM 压力。64、128、224 MiB 相对零压力的匹配平均步时差中位数分别为 −4.14、−5.54、−10.85 ms。224 MiB 仅有两对，以上成功子集没有观察到随工作集压力增大而增加的步时、加载等待或页错误。该现象没有提供 RAM 压力加速训练的证据。

三个 352 MiB 和一个 224 MiB 尝试均在进入稳态步循环后触及 1,280 MiB RAM 安全线。它们是 **RAM_SAFETY_GUARD** 中止，失败栈已归档。失败报告未生成完整步时画像，成功样本的时延不能填补这些重复。未观察到 CUDA OOM，也没有获得安全线以下的持续稳态样本。B 固定 ResNet18 的同一个计划，无法凭这组观测比较哪个不同计划更耐 RAM 压力。

[逐步存档](../../../../experiments/hera/h2_6/results/B/calibration.jsonl.gz) · [全尝试日志](../../../../experiments/hera/h2_6/results/B/run_logs.jsonl) · [配对差值](../../../../experiments/hera/h2_6/results/calibration/matched_contrasts.json)
