# 并行计划生成

~~~mermaid
flowchart TD
    C["同型 GPU type/hosts/cards 与固定 PP Stage 数"] --> M["模型 JAXPR 划出前后向层"]
    M --> A["按 GPU roofline 算每层负载和分数"]
    A --> P["DP 枚举连续 partition；规范化每 stage GPU 卡数"]
    P --> H["按通信 hint 和 L2 选择分区"]
    H --> L["logical shape：stage 内 DP × MP"]
    H --> N["可选非支配集合与 plan_set"]
    L --> X["按物理 submesh 编译 Stage HLO"]
    X --> E["算子画像与流水线端到端估计"]
    E --> W["跨 Cell 用估计秒数选择 stage 数"]
~~~

| 步骤与调用者 | 输入 | 输出与状态 |
| --- | --- | --- |
| Runtime profiler → prepare_model_and_transform_jaxpr | InputConfigs、Cell、PipelinePlanner、virtual mesh | 前后向 stage 的 JAXPR、调度、变量及 donation 映射、submesh；真实 profiler 取一个本地 XLA device 来画像，virtual mesh 表示待估算整形状。[模型准备 · runtime/jaxpr/runtime_profiler.py:744–781](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L744-L781) · [项目实际转换函数 · runtime/jaxpr/transform_jaxpr.py:326–394](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/transform_jaxpr.py#L326-L394) |
| _auto_cluster_layers_into_stages → _alloc_layer_gpu_fracion | layer FLOPs、内存量、目标 GPU 类型 | 计算负载建模使用 roofline。_optimize_gpu_fraction 中直接做归一化计算负载 × num_gpus，内存约束求解器被注释；这与后来 logical-shape 或 profiler 的显存校验分开。[layer 输入量 · runtime/pipeline/planner.py:347–399](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L347-L399) · [实际 fraction 计算 · runtime/pipeline/planner.py:560–605](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L560-L605) · [两段 roofline · runtime/pipeline/roofline.py:15–72](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/roofline.py#L15-L72) |
| _gen_auto_pipeline_plan → _enum_all_partition_plans_dp／_enum_cand_shardings／_normalize_gpu_sharding | 前向层列表、num_stages、最少层数、GPU 总数、阶段分数 | 枚举连续前向分区与幂次卡数分配，按 L2/活动通信目标筛选；反向层按镜像构造。PipelinePlan 绑定 stage layer、mesh 与 cardinality。[先产生分区与卡数候选 · runtime/pipeline/planner.py:894–935](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L894-L935) · [选分区与反向 · runtime/pipeline/planner.py:1051–1083](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1051-L1083) · [sharding 和分区穷举实现 · runtime/pipeline/planner.py:1585–1730](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1585-L1730) |
| Cell.enum_parallel_plans ← load_model_and_generate_sharded_hlo | 已配置 PipelinePlan，minimal/uniform/auto 模式 | minimal 试各 stage 纯 DP 或纯 TP，stage 数等于 GPU 总数时每 stage 单卡；uniform 要求均匀 sharding，枚举对称逻辑形状；auto 用 hints 或强制形状。所有 stage 的 DP 不超过 local batch。[枚举模式 · runtime/cell/cell.py:228–308](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L228-L308) · [auto · runtime/cell/cell.py:310–379](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L310-L379) |
| StageShape + submesh → _shard_stages_and_gen_hlos | stage 的 DP/MP、cell 的 PP、设备几何和模型 | stage 内用 DP×MP 的逻辑 mesh，代码将张量并行抽象为 model parallel；PP 由 stage 数与映射表达，非均匀 stage 的 DP×MP 按各 stage 自身卡数。随后生成原始 sharded HLO 与优化后的 HLO。[类型结构 · runtime/jaxpr/utils.py:163–183](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/utils.py#L163-L183) · [每 stage 形状 · runtime/pipeline/planner.py:1732–1747](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L1732-L1747) · [编译与中间件写出 · runtime/jaxpr/runtime_profiler.py:828–890](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L828-L890) |

画像估计与搜索均依赖设备类型和 layout。改变配额时须使用新形状的 Cell / tuning 键，或者按 Runtime 路径重新调用 Alpa。对不同 GPU 设备缺少能力信息或画像时，有效覆盖范围需要实测，不能由候选可以生成这一事实推出。[缓存身份 · runtime/jaxpr/utils.py:422–450](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/utils.py#L422-L450) · [新资源转换 · runtime/crius_runtime.py:596–629](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L596-L629) · [真实搜索入口 · runtime/crius_worker/worker_runtime.py:412–429](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L412-L429)
