# HERA H2.6 阶段总结

## 结论

| 问题 | H2.6 结果 |
| --- | --- |
| CPU 配额如何影响训练？ | 有两条预取线程时，10%→20% 的平均步时配对差中位数为 ResNet18 −92.20 ms、MobileNetV2 −103.07 ms，五个配对全部缩短。20% 以上收益递减；关闭预取时，仅提高配额没有方向一致的收益。 |
| Host RAM 压力是否改变性能？ | 逐页触写使真实工作集上升。0–224 MiB 成功样本未见持续变慢；352 MiB 全部触发安全中止，无法得出该档稳态步时。 |
| CPU/RAM 干扰能否分开测？ | 双进程追加 CPU 将两模型的平均步时配对增加 +172.56 / +155.54 ms。双进程的两个 160 MiB 档都触发保护。共享 CUDA 上下文补测四档各五对，验证 CPU 增量拖慢两模型，64 MiB RAM 及其交互差没有稳定方向。 |
| CPU 紧张时适合哪些计划？ | 在已测两个 CNN 和当前输入管线上，保留两条预取线程。若能取得约 20% Windows quota，步时远低于 10%，继续增加配额的收益较弱。Windows 配额是 Job 周期比例，无法据此推断物理独占核数。 |
| RAM 紧张时适合哪些计划？ | 当前只验证了固定 ResNet18 计划及共置增量压力。成功运行的工作集与模型差异可用于提出候选；还不足以排序 RAM 受限下的不同执行计划。 |
| 真实画像能否用于硬准入？ | 91 条正式独立进程画像均可核验。完整可部署上界仍为 UNKNOWN，P95×1.25 在 A 的 CPU 样本中已出现一次留一低估。严格组和未认证估计组全部按原账本拒绝。 |
| 资源感知是否改善整批完成效率？ | 128 次真实画像驱动回放中，Pressure-Gated / Opportunity-Aware 在有完整集合的 12 条输入上均与 Sequential 持平。配置代理的两条宽松 trace 避免了 Static Cost 的退化。离线假设会改变可行计划和准入，真实硬准入结论保持不变。 |

原矩阵共 115 个作业尝试，91 个完整 GPU 画像与 24 个内存安全中止。补充矩阵共 20 个完整双模型组，保持独立口径。146 项 CPU-only 测试以及正式画像的 JSON Schema、实际采集器 SHA256 和结果清单已核验。

## 环境和范围

实测使用 Windows 11、RTX 3060 Laptop 6 GiB、WDDM 546.30 和 PyTorch 2.7.1 CUDA 11.8。已注册的 Ubuntu 22.04 WSL 虚拟磁盘挂载失败，无法进入 Linux GPU / cgroup v2。H2.6 另建 Python 环境，CUDA 包单独保留相同版本，NumPy、Pillow、psutil 等使用既有基础 Python 的版本。H2.5 代码、画像和环境均保留。

矩阵、随机种子和内存安全上限在正式 CUDA 采集前冻结。运行前固定 CPU affinity、训练计划、CUDA allocator guard，并检查内存。数据来自 CIFAR-10 的同一个已核验训练分片。结果分为真实训练画像和相同画像驱动的模拟回放。H2.6 未使用公开性能画像拼接训练配置，假定的准入证据单独标记为 `SYNTHETIC_FIXTURE`。

[冻结矩阵](../../../../experiments/hera/h2_6/design.json) · [平台](../../../../experiments/hera/h2_6/results/platform.json) · [运行环境版本](../../../../experiments/hera/h2_6/results/runtime_lock.json) · [CIFAR-10 输入校验](../../../../experiments/hera/h2_6/results/input_dataset.json)

## 复现

在仓库根目录用 PowerShell 运行。仅复核已归档数据时，前五条命令不需要 GPU，`verify` 需要 `jsonschema`。生成分析和回放时写入新的目录，保留已归档实测、回放与校验清单。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -q
python -B -X utf8 -m experiments.hera.h2_6.verify
$h26 = 'experiments/hera/h2_6/results'
python -B -X utf8 -m experiments.hera.h2_6.analyze --raw $h26 --out out/h26-calibration
python -B -X utf8 -m experiments.hera.h2_6.run_replay --calibration out/h26-calibration --out out/h26-replay
```

重新采集需要一张容量相当的 CUDA GPU、Windows Job 控制能力和符合矩阵的可用 RAM。使用独立的 Python 3.13 环境，安装运行环境清单中的 PyTorch CUDA、torchvision、Pillow、NumPy、psutil 和 JSON Schema 版本。把已校验的 CIFAR-10 原始二进制归档放到命令中指定的位置。顺序运行 A、B、C，保留 stdout 与每阶段输出。资源不足时遵循原有安全中止并保留失败。

```powershell
$py = '.\.venv-h26\Scripts\python.exe'
& $py -B -X utf8 -m experiments.hera.h2_5.workloads --archive cifar-10-binary.tar.gz --out out/h26-cifar
foreach ($phase in 'A','B','C') {
  & $py -B -X utf8 -m experiments.hera.h2_6.collect --data out/h26-cifar --out "out/h26-raw/$phase" --experiment $phase
}
& $py -B -X utf8 -m experiments.hera.h2_6.shared_context --data out/h26-cifar --out out/h26-raw/C-shared-context
```

## 报告和原始记录

- [CPU 配额敏感性](CPU_SENSITIVITY_REPORT.md) · [A 原始画像和日志](../../../../experiments/hera/h2_6/results/A/)
- [Host RAM 压力](HOST_RAM_PRESSURE_REPORT.md) · [B 原始画像和日志](../../../../experiments/hera/h2_6/results/B/)
- [单 GPU 共置干扰](COLOCATION_INTERFERENCE_REPORT.md) · [C 原始画像和日志](../../../../experiments/hera/h2_6/results/C/)
- [资源需求与误差校准](RESOURCE_DEMAND_CALIBRATION.md) · [完整分析](../../../../experiments/hera/h2_6/results/calibration/)
- [真实画像驱动回放](REAL_PROFILE_REPLAY_REPORT.md) · [逐作业、逐 trace 和准入](../../../../experiments/hera/h2_6/results/replay/)
- [SHA256 清单](../../../../experiments/hera/h2_6/results/SHA256SUMS.txt)
