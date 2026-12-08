# AP 执行与画像数据流

论文 `3.2–3.6 给出 Grid、Proxy Plan、估计、调度和 AP Runtime 的抽象。表格逐项定位固定提交的调用边界。源码在产生分片 HLO 之前构建 Pareto 候选。之后才分析、测量并输出代理的迭代时间。[Arena 论文](https://arxiv.org/html/2403.16125v2#S3)

```mermaid
flowchart LR
  A["模型 / batch / GPU 资源"] --> B["固定布局枚举 PP"]
  B --> C["Cell + PipelinePlanner"]
  C --> D["分区、每阶段 DP/MP 候选"]
  D --> E["Pareto 剪枝与代理选择"]
  E --> F["生成分片和优化 HLO"]
  F --> G["算子实测及通信估计"]
  G --> H["GPipe 迭代时间"]
  E --> I["tuning DB 计划字符串"]
  H --> J["计时库 / CPU 查询"]
  J --> K["调度器 GPU 配额"]
  K --> L["Runtime 资源与剪枝提示"]
  L --> M["Alpa 重新构建并搜索"]
```

| 阶段 | 输入 → 输出与状态 | CPU-only 与公开数据 |
| --- | --- | --- |
| Grid Generation | `gen_cand_cell_prof_configs()` 以给定同型 GPU 形状、模型、batch、microbatch 枚举 `cand_num_stages`，输出 `ProfileConfigs` 数组。 | 枚举本身可在 CPU 实现。固定 Runtime 的脚本入口牵涉 JAX/Alpa 导入。发布 tuning DB 仅覆盖少数 Cell。[crius_cell_profile.py:34](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_cell_profile.py#L34-L73) |
| Cell Generation | `estimate_one_cell()` 从硬件配置得到 `Cell`，存 `num_hosts/num_devices_per_host/num_gpus/num_stages`，挂 `pipeline_plan`、`parallel_plans` 与 `perf_lookup_table`。 | 对象状态和配置转换是 CPU 可表达结构。构造完整实测输入仍依赖设备 mesh 与模型。[runtime_profiler.py:1890](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1890-L1945) [cell.py:28](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L28-L77) |
| Pipeline Partition | `prepare_model_and_transform_jaxpr()` 准备模型和训练 Jaxpr。`PipelinePlanner.cluster_layers_into_stages()` 输出分层 ID、mesh 映射、每阶段 GPU quota。`_global_stage_all_logical_shapes` 成为 Cell hints。 | 分区、Roofline 与 DP 的算术可以 CPU 计算。原入口依赖 JAX 图、Alpa、设备表和通信表，未在当前 CPU-only 环境重放。[transform_jaxpr.py:326](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/transform_jaxpr.py#L326) [planner.py:611](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L611-L715) [planner.py:835](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L835-L1083) |
| Pareto 与 Proxy | `gen_pareto_plan_set_for_tuning()` 从候选分区与每阶段形状取近似前沿，以 L2 排序并记录 `_estimated_optimal_plan`，`Cell.enum_parallel_plans()` 选要 profile 的计划。 | Pareto 纯 CPU 算术可表达。公开 tuning 库有哈希字符串，没有完整 hints 或每个候选的耗时。[cell.py:448](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L448-L577) [runtime_profiler.py:783](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L783-L820) |
| Sharded HLO | `_shard_stages_and_gen_hlos()` 消费逻辑/物理 mesh、Jaxpr stages 和调度，生成 sharded/optimized HLO 文本、跨阶段变量大小。`HLO_LOG_PATH` 保存中间结果。 | 当前实现含 XLA GPU 局部设备访问。没有能与公开 `estimate_all` 行逐一连接的 HLO 索引或配置，本轮未执行该阶段。[runtime_profiler.py:365](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L365) [runtime_profiler.py:612](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L612-L629) [runtime_profiler.py:828](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L828-L883) |
| Operator Profiling | `parse_hlo_and_profile_xla_ops()` 消费 HLO 和拓扑，重构单设备 XLA compile/execute 输入，逐 forward/backward/apply-grad stage 输出 `IterTimeCollection`；复用重复阶段的计时。 | CUDA GPU 必需。`disable_cupti` 更改测量路径，仍需 GPU。公开 E2E aggregate 提供部分时间分解，无法替代新算子测量。[runtime_profiler.py:1045](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1045) [runtime_profiler.py:1457](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1457-L1523) [hlo_profiler.py:1074](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/hlo_profiler.py#L1074-L1175) |
| Communication Estimation | `_get_cand_comm_groups_and_r2d_map()` 和 `_get_cross_nodes_module_idxs()` 从 mesh 和阶段排列建立通信组与边界，解析 HLO 后按集合通信和跨阶段通信查表。 | 公开 `comm_data/*.pkl` 可支持离线拟合/查表子步骤。真实 GPU/NCCL 网络校准需训练集群。上游对部分缺表调用合成估计，本阶段查询保持原记录。[runtime_profiler.py:891](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L891-L998) [runtime_profiler.py:1116](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1116-L1146) [hlo_profiler.py:649](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/hlo_profiler.py#L649-L811) |
| Cell End-to-End | `constr_e2e_pipeline_iter_time()` 把三类 stage 时延与微批数输入 `_gpipe_e2e_pipeline()`，输出四项 timing。对 profiler 错误分支返回负值。`cell.update_perf()` 用逻辑形状哈希写 E2E。 | 公式本身可 CPU 计算，需要完整阶段 profile 输入。公开数据库可直接读取最终已观察时间，无法逆推各阶段独立布局。[runtime_profiler.py:1560](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1560-L1720) [runtime_profiler.py:1998](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1998-L2015) |
| 跨 Cell 汇总 | `crius_cell_profile.main()` 按 PP 遍历，比较各代理 E2E，把最短的 PP 写 `selected_cell_num_stages`。均匀遍历另产 `estimate_all`。`gen_prof_database.py` 提供 Simulator 转换入口。 | 发布 `optimal` 只有标量；Pareto DB 的唯一 selected PP 记录为 Wide ResNet 1B、batch 256、microbatch 16、A40 2×2、PP=2。[crius_cell_profile.py:92](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_cell_profile.py#L92-L153) [gen_prof_database.py:98](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L98-L143) |
| Runtime 消费 | `_dispatch_job()` 发 GPU 实体位置、模型和剩余步数及 `prune_prompt`。worker 走 `--optimize_with_alpa`，并行方案与编译在该进程中确定。 | 源码能断言调用链与传参；硬件运行与精确 tuner 恢复未知。详见 [Runtime 审计](RUNTIME_RECONFIGURATION_AUDIT.md)。[crius_runtime.py:596](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L596-L713) [worker_runtime.py:409](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L409-L437) |
