# Arena Adaptive Parallelism 架构

固定提交中有三条可分开的消费路径。CPU 仿真读取发布的性能表，GPU 画像入口将 Cell 方案映射到 JAX/HLO 与算子性能，Runtime 调度则发送新的资源形状并请求 Alpa 搜索与运行。CPU 仿真的 AP 开关不会执行后两条路径。[仿真数据库及 AP 开关 · simulator.py:63–94](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py#L63-L94) · [Cell 画像入口 · runtime/jaxpr/runtime_profiler.py:1840–2016](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1840-L2016) · [Worker 真实执行入口 · runtime/crius_worker/worker_runtime.py:408–438](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L408-L438)

~~~mermaid
flowchart LR
    T["Philly 到达流"] --> S["CPU Simulator"]
    S --> Sch["Scheduler / baseline"]
    Sch --> DQ["DatabaseQuerier"]
    DB["发布的 optimal 标量与 DP 显存表"] --> DQ
    Sch --> CRS["GPU CRS 快照与提交"]
    Model["模型、划分数、同型设备形状"] --> Cell["Cell + PipelinePlanner"]
    Cell --> HLO["JAXPR / stage HLO"]
    HLO --> Perf["算子与通信画像 / 端到端估计"]
    Cell --> Tune["plan_set / selected_cell_num_stages"]
    Perf --> Logs["分路径的 prof_log"]
    Logs -. "离线归并与规范化" .-> DB
    RS["Runtime 调度"] --> RM["按 CRS 构造派发"]
    RM --> W["Worker: Ray / Alpa 搜索并执行"]
    Tune -. "设计上的剪枝接口；发布缺入口实现" .-> RM
~~~

| 视角 | 此提交可定位的内容 | 范围与证据 |
| --- | --- | --- |
| 论文 | 按资源与流水级数分 Grid；Grid 内分析 proxy，跨 Grid 画像，为调度选择代表 | 属于论文设计，本文以 §3.2–3.6 对照。 [Arena EuroSys preprint](https://arxiv.org/html/2403.16125v2) |
| 静态 planner/profiler | Cell 记录一个执行子空间；构造前后向 stage、设备 sharding、逻辑形状。产出估计的计算/通信/迭代值与候选 plan_set | 需要 JAX/XLA 等真实 profiler 依赖；本阶段只读源码。[Cell · runtime/cell/cell.py:28–76](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L28-L76) · [准备和枚举 · runtime/jaxpr/runtime_profiler.py:744–837](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L744-L837) |
| CPU Simulator | _is_alloc_feasible、_get_delta_thr、_get_iter_time 经 DatabaseQuerier 消费已发布数据 | sched_with_opt 用 only_opt 标量；默认 search_max 依数据库节决定是遍历计划还是标量回退。enable_alpa 只设仿真变量。[仿真消费 · scheduler.py:149–300](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L149-L300) · [分支 · db_querier.py:208–351](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L208-L351) |
| GPU Runtime | 调度器仍产生 CRS；CriusRuntime 形成 suspend、dispatch，Worker 启动按形状配置的训练进程 | 存在从 Runtime 到 Alpa 的实现；ParallelTuner 引用的模块不在固定树中，实际完整的提示链和 GPU 执行均为 UNKNOWN。[补充模块引用 · runtime/crius_runtime.py:24–31](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L24-L31) · [派发 · runtime/crius_runtime.py:596–737](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L596-L737) · [执行入口 · runtime/crius_worker/worker_runtime.py:408–438](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L408-L438) |
| 当前公开画像 | prof_database.pkl 的 optimal 标量和 dp_mem.json 在仿真主路径；旁路 artifact 保留估计的五元组及 tuner 存档 | 标量处没有 layer/shape/网格候选和 plan handle。详见 [画像数据流](PROFILE_PIPELINE.md)。[加载路径 · db_querier.py:65–85](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L65-L85) · [标量消费 · db_querier.py:208–245](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L208-L245) |

观察到的关系见 [仿真审计](A0_1_SIMULATION_AUDIT.md)，GPU 数量和同型组确实变化而 AP 查询返回的是标量吞吐。
