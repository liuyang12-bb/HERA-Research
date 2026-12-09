# HERA H2.9.2

本阶段在 H2.9.1 的固定提交 `afce2a89e5980742a63974baddff3cf230d1653c` 上完成。运行范围为 CPU-only 功能测试、原生策略 smoke 和固定小规模回放。

## Gavel 计量与事件

H2.9.1 的共同回放把策略求解子调用的 **44.6387 ms** 与包含该子调用的 worker assignment **46.8360 ms** 相加，给出 **91.4747 ms**。按旧归档的同一份计时数据修正，总值为 **46.8360 ms**。H2.9.2 按动态嵌套标出每条计时的作用域，总值累计最外层调用，策略求解另作子阶段。该规则同时应用于墙钟与进程 CPU 时间；如果求解调用本身位于最外层，它也进入总值。[H2.9.1 原始共同回放](../h2_9_1/results/primary/gavel-common.json) · [H2.9.2 修正记录](results/gavel-common-default.json)

原始共同 trace 中，j09/j10 在 **300 s** 到达，在 **340 s** 的旧微任务轮末进入 `add_job()`。当时没有 worker assignment。旧分配最近一次在 **116 s** 重算，新作业没有其中的正份额，距离默认 **1,920 s** 的重算间隔仍不够。模拟器随后跳到下一次到达 **600 s**。这次先空分配，接着在无未来到达、无正在运行微任务时把 reset 时间清零，并在同一 600 s 重算后启动两作业。

| 一卡探针 | 原生观察 |
| --- | --- |
| 运行时有新到达 | j01 在 30 s 到达，60 s 才被接收并分配。j00 的首次等待为 0 s，启动后暂停 24 s。 |
| 存在等待作业且还有未来到达 | j02 在 108 s 已进入调度器，148 s 旧作业结束后一轮为空。模拟器跳到 600 s，重算后先运行 j03，j02 在 624 s 启动。 |
| 存在等待作业且后续无到达 | 前段与上例相同，148 s 同一时刻先空分配，随后强制重算并启动 j02。 |

命名配置 `gavel-common-reset60` 将最小重算间隔改为 60 s。j09/j10 在 340 s 准入，j11 仍受微任务边界影响，从 600 s 到达等到 604 s 进入。1,920 s 的原生默认配置单独归档。延迟来自模拟器事件推进和原生间隔门控。重复计时源于适配层。新归档默认共同回放的墙钟总计 63.6159 ms，策略子阶段 60.2445 ms。[默认配置](results/configs/gavel-common-default.json) · [60 s 对照](results/gavel-common-reset60.json) · [上游事件循环](https://github.com/stanford-futuredata/gavel/blob/c4fa40097339e9608ab71fd64c8bdea96a5e4a4c/scheduler/scheduler.py#L1256)

## HERA 搜索预算

`bounded` 是适配器默认模式。读取 H2.8 原始 SearchConfig，使用每作业 5 ms、每轮 100 ms 和全部计数上限。墙钟由协作式检查执行。单个已进入的操作可跨越检查点，因此这两个值不是实测最坏延迟。显式 `deterministic_replay` 只关闭两项墙钟截断，保留计数预算、原评分和硬准入。回放保留每轮候选数、各决策 `complete_search`、搜索耗尽或等价裁剪标签、`SEARCH_INCOMPLETE` 与实际耗时。

可控时钟测试强制 `JOB_TIME`，核验作业仍待调度、无候选被误报为资源不可行、无积分或 lease 留存。受控重试只提交已通过硬准入的候选，释放后账本归零。确定性 smoke 做逐决策重复核验。bounded smoke 启动并完成 12/12 个作业，共评估 33 个候选，最终释放全部 GPU，未触发墙钟截断。CPU-only 回归 194 项通过，1 项大规模压力测试按 opt-in 隔离。[bounded smoke](results/hera-bounded-smoke.json) · [重复校验与测试](results/summary.json)

## 可比范围与复现

Rubick 官方策略 smoke 与共同资源适配分别保存。共同场景证据为合成数据，内存压力按容量与工作集处理。比较受计划菜单、GPU 数原生选择、初始放置与非抢占执行语义共同影响。运行中弹性变更、真实训练干扰、不同 SKU 和大规模搜索仍待验证。[Rubick 接入报告](RUBICK_INTEGRATION.md) · [共同资源回放与逐作业结果](COMMON_RESOURCE_REPLAY.md)

在新分支根目录使用已装好 H2.9.1 依赖的 Python 3.13 环境。已检出固定版本的子模块时，可直接运行：

```powershell
python -B -m experiments.hera.h2_9_2.run --out "$env:TEMP\hera-h2-9-2"
$env:HERA_H28_LARGE_TESTS = '0'
python -B -m pytest -q -p no:cacheprovider tests/hera
```

首次检出时，先运行 `git submodule update --init upstream/gavel`。Windows 上的固定 Rubick 提交含三个带冒号的原始日志文件。下面的 PowerShell 命令适用于全新 checkout 中空的 `upstream/rubick`，按固定提交稀疏检出运行所需的 `sched/`。NTFS 路径保护的临时覆盖仅作用于两条 Git 命令，三个日志仍留在上游 Git 对象中。支持原始文件名的平台可以直接运行 `git submodule update --init upstream/rubick`。

```powershell
git submodule init upstream/rubick
git clone --no-checkout https://github.com/AlibabaPAI/reconfigurable-dl-scheduler.git upstream/rubick
git -C upstream/rubick -c core.protectNTFS=false sparse-checkout set sched
git -C upstream/rubick -c core.protectNTFS=false checkout --detach 80e85248c65c1ae231e2cf8bbfe0918b7af45c98
```

[依赖](../../../../benchmark/requirements-win-py313.txt) · [冻结配置](../../../../experiments/hera/h2_9_2/design.json) · [CPU-only 测试日志](results/cpu-tests.log)
