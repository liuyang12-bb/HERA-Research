# HERA H2.10

基于 H2.9.2 固定提交 `61e81a9b470fc71002245cd0deddc9dea952f4b9`。本轮使用 H2.9.2 原有的 4 节点 × 2 GPU、12 作业、三个资源条件。原到达流、资源容量、计划参数、步时和 HERA 评分权重保持一致。实验为 CPU-only 合成回放。

- **探针错误已修正。** 用节点与设备类别的空闲数量代替无绑定需求的代表卡 ID。最小复现实测的边际阻断从 `1/1/1` 变为 `0/0/1`，与完整枚举一致。roomy 组 mean JCT 从 135.6667 s 到 112.9167 s，makespan 从 227.5 s 到 173.5 s，双卡作业从 12 个降至 3 个。[探针报告](PROBE_EQUIVALENCE.md)
- **Rubick 加入有限外部回退对照。** 官方提案原有优先级保持，先通过统一硬门。回退随后用固定顺序尝试现有 fast/wide 投影，限每作业 6 个、每轮 24 次和 8 ms 协作式墙钟。CPU-tight 回退启动 5 个作业，RAM-tight 启动 3 个。无可行替代时继续等待真实到达或释放事件。[小规模比较](SMALL_COMPARISON.md)
- **诊断默认关闭。** sampled 用独立 RNG，最多 48 条旁路记录。显式 full 对照验证了三种策略的非计时决策一致。资源积分随提交／释放维护，最终用完整账本复核。逐例输出区分初始化、调度核心、回退子阶段、诊断、回放端到端与写盘耗时。[计量与结果](SMALL_COMPARISON.md)

同菜单控制解释了差距来源。CPU-tight 下 HERA fast/wide 与增强 Rubick 的 12 条逐作业记录一致。RAM-tight 下增强 Rubick 比 HERA fast/wide 的 mean JCT 短 2.125 s，makespan 短 2.5 s。全目录 HERA 在两组可使用 lean 选项。这里的结果适用于固定合成计划、主机容量、非抢占执行和各自提案规则。复杂拓扑、多 SKU、真实训练以及千作业规模仍待验证。

主对照显式使用 `deterministic_replay`。另有一次实际 `bounded` smoke，以及以可控时钟验证预算耗尽的回归测试。bounded 实际完成 12/12 个作业并释放全部资源。CPU-only 测试 199 项通过，1 项千作业压力测试按 opt-in 跳过。

## 复现

在工作分支根目录，用已配置 H2.9.2 依赖和 Rubick 固定子模块的 Python 3.13 环境执行。Windows 首次检出的步骤见已归档说明。[H2.9.2 环境与 Rubick 检出](../h2_9_2/H2_9_2_SUMMARY.md)

```powershell
python -B -m experiments.hera.h2_10.run --verify-diagnostics --out "$env:TEMP\hera-h2-10"
$env:HERA_H28_LARGE_TESTS = '0'
python -B -m pytest -q -p no:cacheprovider tests/hera
```

[冻结配置](../../../../experiments/hera/h2_10/design.json) · [逐作业、逐轮结果和原始日志](results/) · [写盘耗时与校验](results/logs_manifest.json)
