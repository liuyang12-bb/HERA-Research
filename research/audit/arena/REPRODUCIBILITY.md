# Phase A0.0 复现记录

## 固定输入

- 官方 Arena 版本为 `87b09e9109158e351803a940ef089b75d581485a`，工作区状态和 gitlink 问题见 `DOWNLOAD_MANIFEST.md`。
- `SHA256SUMS.txt` 以 GitHub 仓库根目录为基准，覆盖公开副本中的文件。官方画像、DP 显存表和 Philly 源 CSV 由固定提交的 Arena 子模块提供。
- 项目使用 Micromamba 2.10.0。本地 Windows 安装归档的 SHA-256 为 `6283f25f8142606d86e81a43c7103b5d4f1d5c2027e3f9d7326eff23b33930d8`。项目 Conda 前缀启用 Python 3.13.9 并隔离用户 site-packages。
- `conda-lock-win-64.txt` 明确各包构建及 MD5，离线 dry run 解析 37 个 Conda 包。`requirements-sim.txt` 固定所有 pip 包版本，`pip check` 返回无破损依赖。
- 仿真固定 3 个节点、6 张模拟 GPU（4 张 A40 和 2 张 A10）、300 模拟秒的原版调度轮及 1.0 作业密度。四种策略共享原始画像、trace 子集和观测窗口。按官方示例，仅 `crius` 使用 `sched_with_opt`，四种策略启用画像驱动的 AP 仿真。
- 最终筛选在原始 Philly CSV 中按顺序选取前两个满足条件的作业。原始 GPU 请求为 A40 或 A10 的 1–2 卡，初始设备布局有正的精确 optimal 画像并在一轮内，同一布局还须通过原版基线 DP 显存与画像可行性检查。逐行来源、作业字段、配置和哈希记录在各次 `smoke-config.json`。

## 运行记录（本地目录标识）

| 目录或日志 | 记录 |
| --- | --- |
| `experiments/smoke/a0_0-runner.log` | 输入准备尝试。研究脚本调用查询器时用到了其默认相对路径，从项目根目录找不到数据库。后续显式传入已核验的上游画像路径。 |
| `experiments/smoke/a0_0_verified/` | 首组 3 个作业运行 240 轮，四种策略独立退出、两项基线求解器均返回 optimal。观测窗口内尚无作业完成。 |
| `experiments/smoke/a0_0_results/` | 相同作业延长到 2000 轮。Gavel 完成 2/3。`moe__1.3B`、batch 512 的单卡配置在 `dp_mem.json` 为 `-1`。首版研究筛选脚本沿用 Crius 默认策略标签，导致该检查被跳过。Gavel 日志记录了接纳后分配失败，两次重启也未成功。 |
| `experiments/smoke/a0_0_baseline_compatible/` | 在筛选脚本显式启用 Gavel 的基线显存检查后，重新从原始 Philly CSV 取首三条合格原始记录，用相同 6 卡集群和 2000 轮执行四种策略。四种策略完成 2/3。第三个作业在原始 CSV 第 57 行，包含 779,760 次迭代，观测窗口结束时仍在运行。 |
| `experiments/smoke/a0_0_final/` | 取前两条基线可行的原始记录，第 32、50 行，维持同一 6 卡集群，统一观测 1000 轮。四种策略均完成 2/2。这是主验收输出。 |

上游代码和画像保留官方版本。修正仅发生在项目外层的 `scripts/run_smoke.py`。复现命令见 `RUN_GUIDE.md`。单次 wall time 取决于主机及缓存。JCT、吞吐与完成数来自每个策略独立的原版输出。

公开版包括研究代码、复现配置、审计报告和汇总指标。原始日志及结果数组保存在本地。
