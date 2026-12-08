# R0 CPU-only 可复跑实验

## 准备

进入 R0 研究分支根目录。Linux 初始化固定 submodule，Windows 使用已核验的检出脚本，仅跳过冒号日志。Python 使用 3.13.9 和 [锁文件](../../../environment/rubick/requirements-cpu.txt)。

```powershell
# Windows
pwsh -File environment/rubick/checkout_windows.ps1
python -m venv environment/rubick/.venv
$py = "environment/rubick/.venv/Scripts/python.exe"
& $py -m pip install --only-binary=:all: -r environment/rubick/requirements-cpu.txt
& $py -I -B -m pip check
& $py -I -B -X utf8 scripts/rubick_r0/audit_profiles.py --rubick upstream/rubick --config research/audit/rubick/CPU_PROBE_CONFIG.json --out experiments/rubick/r0
```

Linux 可使用 `git submodule update --init -- upstream/rubick` 与 `environment/rubick/.venv/bin/python`。查询脚本运行前验证 Rubick commit，输出必须位于上游之外。输入配置、锁文件和两个 checkout 的复跑日志保存在本地 `experiments/rubick/r0`。

## 验收数据

1. 读取 539 条 placement、37 条校准、1,228 条 workload。分开保留来源和 CPU/GPU/带宽缺失，输出覆盖和输入哈希。
2. 用 BERT、Llama7 的原 `PerformanceModel`，各查询有限的 4 GPU 数 × 3 threads 值 × 4 带宽标签。包含 24 对 b=1 与 b=10 的可行值一致性检查。固定 4 卡时，测试 Offload optimizer 的 1/t 关系及普通 DP/ZeRO-DP 的线程不敏感。Llama7 的 `4444` 读到 6 个 3D 候选，最终 3D 预测 1.86205 samples/s，端口返回 DP 失败标记。
3. 用发布的历史 BERT 系数调用原 `validate_bert.validate()`。源码的目标列表上平均绝对百分比误差为 DP 5.41%、GC 4.99%、ZeRO-DP+GA 3.81%、Offload 6.38%。验证代码部分 label 的策略参数有复用，例如 ZeRO-DP+GA 第一处设 `zero_type=0`。这些是 artifact 回放误差，不能推广到其它 GPU 或新运行测量。[validate_bert.py:72](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/artifact/71_performance_model/model/validate_bert.py#L72-L141)
4. 通过公开 `Application` BERT 查 `ga,placement=11`，返回 0.440747 s。同布局不存在的 plan 返回相同 GA 用时，传 CPU 数 8 仍相同。缺布局 `111` 按原函数插值得 0.460631 s，单独标为 `INTERPOLATED`。[applications.py:102](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/applications.py#L102-L130)

[配置](CPU_PROBE_CONFIG.json) · [复跑脚本](../../../scripts/rubick_r0/audit_profiles.py) · [模型复跑结果](CPU_MODEL_PROBE.json) · [校验清单](SHA256SUMS.txt)
