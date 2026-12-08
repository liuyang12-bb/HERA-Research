# HERA Research Phase A0.2

**结论 `PARTIALLY_SUPPORTED`。** CPU 可读取公开 Arena 画像，对覆盖到的均匀 PP/DP/MP 与 GPU 布局做性能比较和候选回放。公开数据暂不支持基于可执行计划、CPU 核数和主机 RAM 需求的联合调度评测。

以 HERA A0.1 `2503971c17e73d5f984762dc8a80d7dd94129780` 为分支起点，以 Arena `87b09e9109158e351803a940ef089b75d581485a` 为数据和源码基线。AP 读取和源码探针在 CPU 环境运行，GPU Runtime 路径采用静态证据。查询使用已有画像，不创建新性能值。`s/iter → samples/s` 是单位计算。

## 已验证的证据

- 54 个模型/batch 键、549 个设备键和 2,054 条有效估计记录。失败记录是 120 个裸 `-1` 和 174 个带并行度的 `+inf`。1,886 个有效三元组键中有 168 个重复且时间冲突。历史估计覆盖 A10/A40/A100，1–16 卡。V100 仅出现在独立的发布标量库。 [画像清点](AP_PROFILE_INVENTORY.md) · [覆盖与缺口](AP_PROFILE_GAPS.md)
- 三个模型配置得到 267 个没有 E2E 冲突的候选，另保留 20 个冲突键。真实 Arena CPU 探针复现原始估计库与 generator tuple 键的消费错误，随后在内存转换样例上验证 6 条 AP 与 DP 查询。 [CPU-only 验证](CPU_ONLY_AP_FEASIBILITY.md) · [候选表](AP_CANDIDATES.csv)
- Cell 计划先按通信和计算不平衡裁剪，代理 GPU profile 后才得到 E2E。调优库 20 个键、156 条计划字符串，仅有一个选中 PP 键。Simulator `optimal` 只有标量。Runtime 以 GPU placement 和剪枝范围重新构造训练进程，实机计划切换和状态连续性为 **UNKNOWN**。 [数据流](AP_EXECUTION_PIPELINE.md) · [Runtime](RUNTIME_RECONFIGURATION_AUDIT.md)

## 研究决策

| 决策 | 范围 |
| --- | --- |
| 第一版能否 CPU-only 开始 | 可以先实现计划身份、数据契约、静态 placement 验证、受限画像查询与可追溯缺测的 replay。数据条件满足后再测 CPU/RAM 约束对可放置性与吞吐的影响。 |
| 何时进入 Rubick | 建议在本阶段人工审核后进入深度源码审计。Rubick 已公开 CPU 线程/通信档位/布局输入及策略、资源请求接口。它们可用于定位独立主机计量的模型接口。 |
| 何时需要真实 GPU | 当要生成未覆盖计划的时间、验证收益和性能变化、评估 GPU 显存与 CPU/RAM 带宽共同限制，以及标定训练状态重配置时。 |

## 三个待解决的接口

1. **计划与时间的稳定连接。** 给 `prof_database_est.pkl` 的 profile row 写出 profiler 版本、microbatch、阶段层切分、每阶段 mesh 和 kernel/通信表版本；建立和 `tuning_database.pkl` 的 plan ID 关联，并核实 `gen_prof_database._process_estimate()` 到 `DatabaseQuerier.search_max()` 的数据契约。[gen_prof_database.py:98](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L98-L143) [db_querier.py:289](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L289-L351)
2. **主机资源量。** 补测每计划/角色/节点的 CPU 核数、CPU-s/iter、主机峰值 RSS/pinned、NUMA 和 PCIe，区分可行性容量和性能模型。以 Rubick `get_plan_with_fixed_res()` 和 `get_pod_requests()` 为下一阶段的可追踪入口。[performance_model.py:57](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L57-L141) [resources.py:49](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/resources.py#L49-L87)
3. **实际切换代价与正确性。** 补齐 `ParallelTuner`/Runtime 外部依赖或建立可验证替代，采集 `old_plan → new_plan` 与 checkpoint/reshard/recompile/加载/失败成本。把数据连接到 `RTEndEvent` 和模拟 `resched_time_debt_table`。[crius_runtime.py:626](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L626-L631) [crius_runtime.py:830](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L830-L858) [scheduler.py:375](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L375-L407)

## 交付导航

| 任务 | 报告 |
| --- | --- |
| A. 画像 | [清点](AP_PROFILE_INVENTORY.md)、[覆盖 CSV](AP_PROFILE_COVERAGE.csv)、[Schema](AP_PROFILE_SCHEMA.json)、[缺口](AP_PROFILE_GAPS.md) |
| B. Planner | [数据流](AP_EXECUTION_PIPELINE.md)、[Grid/Cell](CELL_AND_GRID_IMPLEMENTATION.md)、[Proxy](PROXY_PLAN_DEEP_AUDIT.md)、[Pareto](PARETO_PRUNING_AUDIT.md) |
| C. 查询 | [CPU-only 可行性](CPU_ONLY_AP_FEASIBILITY.md)、[配置](AP_QUERY_CONFIG.json)、[查询结果](AP_QUERY_RESULTS.json)、[上游探针](UPSTREAM_QUERY_PROBE.json) |
| D. Runtime | [重配置链路](RUNTIME_RECONFIGURATION_AUDIT.md)、[限制](RUNTIME_LIMITATIONS.md) |
| E. HERA | [资源数据契约](EXECUTION_PLAN_RESOURCE_SCHEMA.md)、[Arena/Rubick 适配](HERA_PLAN_LEVEL_MODEL.md) |
| 复现 | [输入摘要](AP_INPUT_HASHES.json)、[交付 SHA256](SHA256SUMS.txt) 与 `scripts/phase_a0_2/` |

本阶段到此结束，等待人工审核。
