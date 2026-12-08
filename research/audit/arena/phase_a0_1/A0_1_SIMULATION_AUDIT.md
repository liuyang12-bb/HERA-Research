# A0.1 CPU-only 仿真审计

## 两作业回归

沿用 A0.0 的 Windows Python 3.13.9 环境、原版脚本、两条 Philly 原始行（32、50）与 1,000×300 模拟秒的窗口。对 FCFS、Sia、Gavel、Crius 每种策略分别核对 JCT（2 个）、每轮 throughput（1,000 个）和 queue time（2 个）数组。12 个数组逐元素与文件 SHA-256 均一致，四种均完成 2/2。墙钟耗时不作为回归等值条件。 [回归结构化证据](simulation_evidence.json) · [原版数组输出 · simulator.py:313–368](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py#L313-L368)

| 策略 | JCT 按完成顺序（模拟秒） | 平均样本/秒 |
| --- | --- | ---: |
| FCFS | 193500，183000 | 25.517 |
| Sia | 65400，136800 | 25.499 |
| Gavel | 193500，183000 | 25.517 |
| Crius | 107400，84600 | 23.640 |

## 六作业 Philly burst

选择同一公开 Philly CSV 在 895 秒内到达的原始行 115、118、120、121、124、125（计入表头）。筛选核验原始请求上的正值精确 optimal，以及启用 Gavel 策略门控时的可行 DP 查询。保留所有字段值与顺序。集群为 2 个 A40 节点、2 个 A10 节点（各节点 2 卡），共享 600×300 秒窗口、density=1、enable_alpa=True、仅 Crius sched_with_opt=True。基于 8 卡模拟集群的诊断性 smoke，不用于外推论文大规模结果。 [输入与哈希](simulation_evidence.json) · [构造集群 · simulator.py:166–211](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py#L166-L211) · [到达转换 · simulator.py:245–284](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py#L245-L284)

| 源行 | 到达偏移（秒） | 模型 / batch | 请求类型 / 数量 | 原迭代 |
| ---: | ---: | --- | --- | ---: |
| 115 | 0 | MoE 1.3B / 256 | A40 / 2 | 11272 |
| 118 | 481 | MoE 690M / 256 | A40 / 1 | 10117 |
| 120 | 606 | BERT 1.3B / 128 | A10 / 4 | 28935 |
| 121 | 663 | MoE 2.4B / 256 | A40 / 4 | 16970 |
| 124 | 837 | MoE 690M / 256 | A10 / 4 | 16730 |
| 125 | 895 | BERT 760M / 128 | A40 / 4 | 19832 |

| 策略 | 完成 | 平均 JCT（模拟秒） | 平均吞吐（样本/秒） | 峰值吞吐 | 成功提交时观测到的 GPU 变更 |
| --- | ---: | ---: | ---: | ---: | --- |
| FCFS | 6/6 | 43650 | 22.539 | 88.616 | 放置 6，移出 6 |
| Sia | 6/6 | 42100 | 21.474 | 101.923 | 放置 6，移出 6，缩容 2，换型 3 |
| Gavel | 6/6 | 44050 | 22.521 | 91.884 | 放置 6，移出 6 |
| Crius | 6/6 | 37550 | 20.730 | 99.360 | 放置 7，移出 7，扩容 7，缩容 4，换型 1 |

同一次提交可带多个标签，如缩容且换型。平均吞吐包含全 600 轮中的空闲时间。Sia 求解器在本次回报 11 次 optimal。Gavel 回报 6 次 optimal 和 8 次 infeasible 候选，被拒候选不代表整次运行失败。四个进程退出码均为 0，原版数组覆盖全部 600 轮。 [完整指标与观测计数](simulation_evidence.json) · [接纳求解与拒绝候选 · baselines/gavel_sched.py:270–327](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/baselines/gavel_sched.py#L270-L327)

## 观测点与判定

外部脚本使用 Python sys.setprofile 观察实际函数入口、query flags 和 ResourceInterface.apply_sched 返回时的 owner 变化，未替换 Scheduler、覆写 profile 或截获 solver。保存每次变化的 round、调用者、job alias 与前后 node/GPU/type 列表。观察控制生成额外的墙钟开销，结果表不比较墙钟速度。[实际提交边界 · resources/resource_interface.py:45–65](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/resource_interface.py#L45-L65) · [实际查询边界 · db_querier.py:87–99](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L87-L99)

| 需要确认的行为 | Crius 观察与依据 |
| --- | --- |
| 初始放置与扩容 | 第 0 轮 _fit_new_jobs 放置 job_1，随后 _running_jobs_upgrade_trial 把它从 2 张 A40 扩为 4 张 A40；第 1 轮 job_2 在 A10 先后 1→2→4。[放置之后的升级 · scheduler.py:3310–3357](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3310-L3357) · [已提交升级 · scheduler.py:3012–3087](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3012-L3087) |
| 缩容及换型 | 第 2 轮 _fit_new_jobs 接纳 job_3 时，job_1 A40 4→2，job_2 A10 4→A40 2。同轮另一提交 job_1 又 A40 2→1，接纳 job_6。[按需修正的候选 · scheduler.py:2398–2573](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2398-L2573) · [实际提交 · scheduler.py:3300–3337](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3300-L3337) |
| 完成与释放 | 第 33 轮 job_2 由回收函数移出，随后已有 job_1、job_6 升级。共 6 次完成驱动的优化和回收。第 65 轮完成回收 job_1 之后，重启等待的 job_4 时撤回 job_6；第 148 轮重放 job_6。投机撤回解释 7 次 placed/removed，已完成作业仍为 6。[完成回收 · scheduler.py:1260–1324](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1260-L1324) · [投机撤回及重新提交 · scheduler.py:2802–2848](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2802-L2848) · [事件顺序 · scheduler.py:3362–3396](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3362-L3396) |
| AP 相关路径 | Crius 的 365 次 _is_alloc_feasible、465 次 _get_iter_time、1,112 次 _get_delta_thr 均走 only_opt。Sia/Gavel 的 DP 决策查询另有 only_dp 回退。只观测到性能查询与 GPU 形状变化，GPU execution plan 搜索没有在 CPU 路径运行。[标量与 DP fallback · db_querier.py:208–287](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L208-L287) · [查询 flags · scheduler.py:149–300](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L149-L300) |
| 独立碎片整理 | 流程到达迁移/重启搜索的代码接缝。独立的、同型且同规模的纯碎片迁移是否成功为 UNKNOWN。本次记录的 node_set_change 包含数量/型号一起变的事件。[碎片整理 · scheduler.py:1854–1991](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1854-L1991) |

## 复跑与保存位置

在已初始化上游子模块的 HERA 根目录运行。以下脚本使用已有项目环境，结果目录必须新建。若从公开仓库新克隆，先见 [A0.0 环境说明](../RUN_GUIDE.md)，使用已建立的相同 CPU 环境。使用不同 Conda 前缀时，对应替换 arenaPrefix。

~~~powershell
$project = (Get-Location).Path
$arenaPrefix = Join-Path $project 'environment\arena\mamba-root\envs\hera-arena-sim'
$arenaPython = Join-Path $arenaPrefix 'python.exe'
$env:Path = (Join-Path $arenaPrefix 'Library\bin') + ';' + $env:Path
& $arenaPython -I -B -X utf8 -u scripts\run_smoke.py --output experiments\arena\a0_1\a0_0_replay
& $arenaPython -I -B -X utf8 -u scripts\phase_a0_1\run_trace_audit.py --project-root $project --output experiments\arena\a0_1\philly_burst
& $arenaPython -I -B -X utf8 scripts\phase_a0_1\inspect_profiles.py upstream\arena
~~~

本地 experiments/arena/a0_1/ 分开保存回归与六作业的所有 stdout/stderr、配置、trace 子集、原版结果数组、CRS 变化和查询计数。公开分支包含报告、可复跑工具和不带本机路径/设备 UUID 的摘要。
