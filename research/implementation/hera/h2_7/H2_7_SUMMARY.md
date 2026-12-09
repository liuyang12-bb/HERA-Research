# HERA H2.7 阶段总结

## 审核摘要

H2.7 完成了 2 节点 × 每节点 2 卡的 **80 条主 trace、240 次主策略回放**。另外完成 66 次规模、留出重复、RAM headroom 和时间尺度回放。306 次回放的全部 9,792 个作业都完成。独立的 RTX 3060 Laptop 实测延长窗口 **18/18** 完成。回放与测量分别归档。

| 主基线 | HERA 改善 / 持平 / 退化 | 主矩阵平均相对 JCT 变化 | 95% 种子簇配对区间 |
| --- | ---: | ---: | ---: |
| FastestFeasible | 40 / 40 / 0 | −15.38% | [−16.90%, −13.88%] |
| KneeBestFit | 60 / 20 / 0 | −1.65% | [−1.82%, −1.47%] |

收益主要出现在多个独占 GPU 共享的 **CPU 配额限制成为并发瓶颈** 时。HERA 可以接受略慢的执行计划，让同节点空闲 GPU 获得足够 CPU。仅 RAM 紧张或资源宽松时，HERA 对最快可行策略没有 JCT 收益。KneeBestFit 已解释大部分共同紧张下的收益，CPU 紧张组对它仅有 −0.34% 的模拟优势，保守开销检查不能确认净收益。RAM headroom 上调到 1.40 的小样本中，HERA 对 KneeBestFit 还有两条 JCT 退化。

真实训练支持两种 CNN 的 10%→20% CPU 配额收益。ResNet18 的长窗 20% 步时比 40% 高约 16.6%，说明短窗拐点不能直接泛化。模拟数据假定相同设备模型跨节点复用单跑曲线，以及按约定的 CPU 和 Host RAM 额度预约。没有真实多节点干扰测量或可部署资源上界。物理准入通道保持 UNKNOWN，回放结果不改写原实测记录。

新增 9 项有针对性的验证。全量 155 项 CPU-only 测试通过。H2.6 原始文件、34 个结果校验项和 128 次原回放的非 wall-clock 结果复现。H2.7 的逐作业、容量核对、画像 Schema、时间尺度检查和结果 SHA256 均已核验。

## 复现

在仓库根目录运行以下 CPU-only 命令。重跑时写到新目录，归档结果仍可校验。主回放与敏感性均不需要 CUDA；校验含 GPU 归档的 JSON Schema 需要 `jsonschema`，重新出图需要 Matplotlib。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -q
python -B -X utf8 -m experiments.hera.h2_7.verify
python -B -X utf8 -m experiments.hera.h2_7.run --out out/h27-cluster
python -B -X utf8 -m experiments.hera.h2_7.plot --archive out/h27-cluster
```

延长窗口复测使用之前核验的 Windows CUDA Python 环境和 prepared CIFAR 文件，`--data` 指向包含 `dataset.json` 与 `train.bin` 的目录。每次按同一矩阵独立子进程运行，使用相同的 Windows Job 限额、两条预取线程和原 1.5 GiB allocator guard。在记录启动与稳态物理内存防护的同时，连续供给前后数据，保证预取队列在计时尾端不会用尽。

```powershell
$py = '.\.venv-h26\Scripts\python.exe'
& $py -B -X utf8 -m experiments.hera.h2_5.workloads --archive cifar-10-binary.tar.gz --out out/h27-cifar
& $py -B -X utf8 -m experiments.hera.h2_7.long_window --data out/h27-cifar --out out/h27-gpu
python -B -X utf8 -m experiments.hera.h2_7.gpu_summary --archive out/h27-gpu
```

## 报告与归档

- [实验设计](EXPERIMENT_DESIGN.md) · [画像模型与准入边界](PROFILE_MODEL.md) · [结果与决策路径](RESULTS.md)
- [配置与固定种子](../../../../experiments/hera/h2_7/design.json) · [CPU-only 结果](../../../../experiments/hera/h2_7/results/cluster/) · [延长窗口原始画像与日志](../../../../experiments/hera/h2_7/results/gpu/)
- [结果 SHA256 清单](../../../../experiments/hera/h2_7/results/SHA256SUMS.txt)
