# 单 GPU 真实画像驱动回放

本回放以真实训练中的各计划 repeat median 时延作为预测输入，使用 `MEASURED_PROFILE_SIMULATION` 分类。每个作业剩余 30 个 optimizer steps，每条 trace 两个作业。单 GPU 设备映射从真实 SOLO 画像恢复，任何时刻只允许一个租约。三条到达序列分别为 ResNet 先到、MobileNet 先到和错开 0.05 秒。所有对照使用相同 trace、相同候选、性能画像、候选搜索预算和硬准入。100 模拟秒为安全上限。

- **观察值严格模式。** 12 个具体候选可以生成，具备真实时延和原始物理 placement；硬准入均为 UNKNOWN，确认没有候选被开工。该条两作业 trace 在四种策略下均记录阻塞，无完整 JCT。
- **显式预约条件模式。** 三种资源预算分别为 6,400 mCPU / 4 GiB、2,400 mCPU / 4 GiB 和 6,400 mCPU / 3.5 GiB。在前者 12 个候选均 PASS；后两者各有 2 个 PASS、10 个 FAIL。失败由 CPU 或 Host RAM 假设预算约束引起，即使 GPU slot 尚空闲也会改变计划。该路径实测性能与仿真票据的标签独立。

| 条件 | 策略 | JCT 秒 | 等待秒 | makespan 秒 | 预留占用 GPU / CPU / RAM % | 调度开销 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 宽松 | Sequential | 3.0857 | 0.9484 | 4.2747 | 100.0 / 62.5 / 83.6 | 2.88 |
| 宽松 | StaticCost | 3.2085 | 0.9844 | 4.4482 | 100.0 / 25.0 / 100.0 | 19.73 |
| 宽松 | PressureGated | 3.0857 | 0.9484 | 4.2747 | 100.0 / 62.5 / 83.6 | 23.78 |
| 宽松 | OpportunityAware | 3.0857 | 0.9484 | 4.2747 | 100.0 / 62.5 / 83.6 | 24.59 |
| CPU 预算受限 | Sequential | 3.2085 | 0.9844 | 4.4482 | 100.0 / 66.7 / 100.0 | 2.45 |
| CPU 预算受限 | StaticCost | 3.2085 | 0.9844 | 4.4482 | 100.0 / 66.7 / 100.0 | 7.03 |
| CPU 预算受限 | PressureGated | 3.2085 | 0.9844 | 4.4482 | 100.0 / 66.7 / 100.0 | 6.74 |
| CPU 预算受限 | OpportunityAware | 3.2085 | 0.9844 | 4.4482 | 100.0 / 66.7 / 100.0 | 6.02 |
| RAM 预算受限 | Sequential | 3.0870 | 0.9489 | 4.2763 | 100.0 / 62.5 / 85.7 | 2.86 |
| RAM 预算受限 | StaticCost | 3.0870 | 0.9489 | 4.2763 | 100.0 / 62.5 / 85.7 | 8.52 |
| RAM 预算受限 | PressureGated | 3.0870 | 0.9489 | 4.2763 | 100.0 / 62.5 / 85.7 | 6.47 |
| RAM 预算受限 | OpportunityAware | 3.0870 | 0.9489 | 4.2763 | 100.0 / 62.5 / 85.7 | 5.69 |

所有条件模式的两作业都完成，各行对三条 trace 取均值。预留占用为 held slot/quota/bytes 的时间占比，调度开销为本机 measured wall-clock 且没有扣入逻辑时钟。宽松资源下，Static Cost 选两个 CPU 10% 计划；Sequential 和两种 HERA 动态策略选 `resnet-base`、`mobile-ram3g`，完整 JCT **3.2085 → 3.0857 秒**，makespan **4.4482 → 4.2747 秒**。两种动态策略与 Sequential 持平。CPU 紧预算只容许两个 `cpu10`，RAM 紧预算只容许两个 `ram3g`。单 GPU slot 的占用会让相同 trace 中的另一作业等待，所有放置的 GPU UUID 和节点相同。

这一结果演示单设备上由合同约束驱动的候选过滤和计划取舍。当前对照支持动态策略在宽松条件优于 Static；尚无优于 Sequential 的结果。实际共置训练属于设备时间复用实验，未加入此独占 slot 回放。

```powershell
$R = "experiments/hera/h2_5/results"
python -B -X utf8 -m experiments.hera.h2_5.run_replay --profiles "$R/solo-resnet/profiles.jsonl.gz" "$R/solo-mobile/profiles.jsonl.gz" --out results-local/h25-replay
```

[配对输入和准入](../../../../experiments/hera/h2_5/results/replay/admission.json) · [逐作业](../../../../experiments/hera/h2_5/results/replay/jobs.csv) · [完整决策](../../../../experiments/hera/h2_5/results/replay/decisions.jsonl.gz)
