# Proxy Plan 的选择、序列化与消费

**代理**对应固定 Cell 中用于 GPU 算子 profiling 的代表方案。固定 PP 下先建立候选 layer partition 和每阶段 DP/MP 形状，再从通信与计算均衡角度选择。跨 PP 的比较读取每个代理的 E2E。

- `PipelinePlanner._gen_auto_pipeline_plan()` 先用每个候选分区的理论 intra-stage 通信目标过滤，条件为 `best / value >= (1 - eta)` 或 best 为零，再按 GPU 分数 L2 排序。代码中的 inter-stage 项在这一轮的 objective 被注释掉。保留下来的 planner hints 以分区、stage、逻辑形状为索引。[planner.py:942](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L942-L1083)
- `Cell.gen_pareto_plan_set_for_tuning()` 枚举 hints 中的可行组合。按 L2 给前沿排序并把首项写入 `_estimated_optimal_plan`。`Cell._enum_parallel_plans_auto()` 强制哈希路径能直接解码 stage 形状；正常路径在本 Cell 分区的 hints 逐阶段选最小 `per_stage_comm + addn_comm`，形状改变有 `1.1` penalty。存在估计最优哈希时先断言分区相符，仍执行逐阶段挑选。Pareto 首项与实际编译 DP/MP 需要分别核对。[cell.py:310](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L310-L372) [cell.py:548](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L548-L577)
- `load_model_and_generate_sharded_hlo()` 把所有候选字符串以 `model__size::batch__microbatch::stages::gpu__hosts__per_host` 存至 `plan_set`。字符串 `partition::shapes` 可解回连续层区间和 StageShape。`crius_cell_profile.main()` 再把最小 E2E 所在 PP 写入同资源键的 `selected_cell_num_stages`。[cell.py:88](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L88-L162) [runtime_profiler.py:783](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L783-L807) [utils.py:422](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/utils.py#L422-L488) [crius_cell_profile.py:103](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_cell_profile.py#L103-L147)

## 公开序列化的粒度

实读 tuning DB 得到 20 个 `plan_set`（18 个非空），共 156 条候选字符串，全部 A40、16 microbatches。唯一选中 PP 的键为 `wide_resnet__1B::256__16::a40__2__2`，值 2。该模型同布局 PP=1 的候选包含 `0_15::1_4`、`0_15::2_2`、`0_15::4_1`。候选字符串没有绑定 E2E、CPU、主机资源和 Runtime 实际选中记录。[机器清点](AP_PROFILE_COUNTS.json)

计划字符串、估计三元组和发布标量分别有独立身份。`estimate_all` 属于固定均匀 PP/DP/MP 遍历，记录中没有可拼接 `partition::shapes` 的键。`optimal` 则只有模型和设备键计时。比如选中 PP=2 的 tuning 键与存在同名模型/形状的标量之间，缺少确定方案一致的 provenance。

## Runtime 的计划边界

`CriusRuntime._dispatch_job()` 调用所导入的 tuner 返回 `prune_prompt`。worker 的 `--prune_search_space` 将形如 `l_p,h_p,l_d,h_d,l_m,h_m` 的六维上下界传成 `CRIUS_PRUNE_PROMPT`，再通过 Alpa 进行优化。它不发送 layer/mesh 完整计划。`enable_auto_tuning` 路径还存在独立开关，当前 worker 命令默认走剪枝提示，固定版本没有 tuner 模块可证明怎样将公开 `plan_set` 转成这些范围。此处 **UNKNOWN**。[crius_runtime.py:626](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L626-L631) [worker_runtime.py:409](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L409-L429) [runtime_profiler.py:2129](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2129-L2153) [runtime_profiler.py:2560](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2560-L2573)
