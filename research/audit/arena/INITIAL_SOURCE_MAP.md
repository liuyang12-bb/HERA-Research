# Arena 初步源码地图

对应官方 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`。行号以 `upstream/arena/` 下的文件为准。

| 源文件 | 职责和入口 |
| --- | --- |
| `simulator.py` | CLI 在第 553 行解析参数，`main()`（493）实例化 `Simulator`。`_construct_cluster()`（166）读取节点配置，`_load_trace()`（213）读工作负载，`_submit_jobs()`（245）创建作业，`simulate()`（387）协调事件循环和原始指标存储。 |
| `trace_manager.py` | `TraceManager.load_trace()`（31）把 CSV 行读取为 `ArrivalEvent`，按 300 模拟秒形成调度轮。 |
| `job/job.py` | `ResourceQuota`（25）持有 GPU 型号、数量和 locality，`_best_locality()`（58）按节点卡数确定基础排布。`Job`（93）持有作业状态、剩余迭代与已分配资源，`update_remained_iter_num()`（249）更新执行进度。 |
| `resources/hardware_specs.py` | `NODE_CAPACITY`（33）、`supported_model_cfgs`（65）及 `gpu_specs_suite`（141）提供 GPU 型号、每节点卡数、显存等静态规格。 |
| `resources/resource_abs.py` | `GPUStatus`（22）、`GPU`（29）与 `Node`（55）建模状态和节点占用。`Resources`（117）封装作业的节点到 GPU 映射。 |
| `resources/resource_interface.py` | `ResourceInterface.get_gtype_num_table()`（21）汇总总量或空闲量，`get_crs_table()`（32）构造集群状态快照，`apply_sched()`（45）把策略计算的 CRS 表写回节点、GPU 状态和 GPU 到作业占用表。 |
| `db_querier.py` | `DatabaseQuerier`（55）加载画像和 DP 显存表。`query_db()`（87）通过 `QueryConfigs` 查询模型/批大小/GPU 类型与放置，返回可行性、吞吐和可用的 `ProfData`。 |
| `scheduler.py` | `Scheduler`（76）持有资源接口和画像查询器。`schedule()`（3462）更新完成作业，处理已有作业与新入队作业，再推进时间和汇总指标。`_get_iter_time()`（274）与 `_get_delta_thr()`（184）连接画像查询。 |
| `baselines/fcfs_sched.py` | `FCFSSched`（25）的 `schedule()`（286）调用 FCFS 的入队和重启逻辑，同样通过资源接口提交状态。 |
| `baselines/sia_sched.py` | `SiaSched`（38）的 `schedule()`（763）触发 goodput 优化。核心入口包括 `_init_throughput_model()`（79）、`_gen_goodput_matrix()`（466）和 `_optimize_global_allocation()`（198），CPU 求解器为 GLPK_MI。 |
| `baselines/gavel_sched.py` | `GavelSched`（48）的 `schedule()`（533）触发分配。`_gen_thr_matrix()`（248）将各 GPU 类型的画像转为吞吐矩阵，`_optimize_global_allocation()`（74）调用 CPLEX。 |

原版入口调用关系为 `simulator.py::__main__ → main() → Simulator.simulate()`。本项目脚本实例化同一 `Simulator`，传入六卡集群、官方 trace 子集和每种策略的运行参数。初始化时，`crius` 选择 `Scheduler`，`fcfs`、`sia` 和 `gavel` 分别选择对应子类。

每轮先由 `Simulator._submit_jobs()` 建立 `ResourceQuota`、调用 `Scheduler._get_iter_time() → DatabaseQuerier.query_db()` 并提交作业。`Simulator` 在第 466 行调用当前策略的 `schedule()`。策略从 `ResourceInterface` 获取 CRS 状态，查询画像估计吞吐与可行性，再由 `apply_sched()` 更新 GPU 对象和节点占用。`Scheduler._get_end_job_metrics()`（423）在完成时记录 JCT，`Simulator._update_and_store_sched_metrics()`（313）写出数组。

下一阶段可以先追踪 `scheduler.py` 的 `_fit_new_jobs()`（3254）和 `_optimize_running_jobs()`（3362），再衔接 `DatabaseQuerier.query_db()` 的 locality 画像回退与 `ResourceInterface.apply_sched()` 的分配落地。此处只记录仿真入口和基础调用关系。
