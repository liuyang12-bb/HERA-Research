# HERA H2.2 实现

H2.2 从 H2.1 提交 `8f5c665df1363fe63ac64f854059b3565553ce8` 开发。原有 H2.1 模型、Adapter、可行性检查、账本和自动化测试接入本阶段的正常执行路径。Arena `87b09e9109158e351803a940ef089b75d581485a` 和 Rubick `80e85248c65c1ae231e2cf8bbfe0918b7af45c98` 继续使用原有 Gitlink。

| 模块 | 入口 | 行为 |
| --- | --- | --- |
| 候选 | `CandidateGenerator.generate` | 逐 Plan 枚举可绑定放置，绑定证据、去重、限制 Top-K |
| 画像 | `CandidateGenerator.project` | 接收 H2.1 Adapter 查询结果，保留来源键、单位、状态和缺失项 |
| 放置 | `JointPlacementOptimizer.propose/evaluate` | 绑定节点、GPU、rank、NUMA 和链路，然后交给 H2.1 逐域核账 |
| 准入 | `Scheduler.schedule(snapshot, jobs, candidates)` | 提供三种排序；全部成功路径经过检查、原子预留和提交 |
| 回放 | `TraceReplay.run` | 处理提交、调度轮、完成、释放，记录事件和占用时间 |

## 复现

从仓库根目录运行。验证使用 Windows 和 Python 3.13.9，依赖 Python 标准库与已提交的审计 CSV。回放命令的工作目录可以是任意仓库根目录，不需要初始化 Arena/Rubick 子模块。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -v
python -B -X utf8 -m experiments.hera.h2_2.run_replay --out experiments/hera/h2_2/results
```

共 104 项通过，其中 H2.1 51 项、H2.2 新增 53 项。新增测试覆盖候选标识和证据隔离、Top-K、GPU SKU、逐节点 CPU/RAM、NUMA、PCIe、跨节点 gang、GPU-only 最终准入、Sequential 回退、Joint 碎片选择、generation 冲突、提交异常回滚和事件释放顺序。

## 文件

| 内容 | 路径 |
| --- | --- |
| 候选构建 | [hera/candidates](../../../../hera/candidates/) |
| 放置搜索 | [hera/placement](../../../../hera/placement/) |
| 调度和事件 | [hera/scheduler](../../../../hera/scheduler/) |
| 测试 | [候选与放置](../../../../tests/hera/test_h2_2_candidates.py)、[调度与回放](../../../../tests/hera/test_h2_2_scheduler.py) |
| 实验与原始结果 | [experiments/hera/h2_2](../../../../experiments/hera/h2_2/) |
| 报告 | [汇总](H2_2_SUMMARY.md)、[实验](EXPERIMENT_REPORT.md)、[限制](LIMITATIONS.md) |
