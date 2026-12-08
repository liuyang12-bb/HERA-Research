# Runtime 重配置链路

证据来自固定提交的静态调用链。实机 AP 成功切换、训练状态连续性与耗时均未在本阶段执行。

```mermaid
sequenceDiagram
  participant S as Scheduler
  participant R as CriusRuntime
  participant W as WorkerRuntime
  participant A as Alpa trainer
  S->>R: 运行队列 / job.resource_alloc
  R->>W: suspend 旧 try
  W-->>R: executed iterations / stage construction time
  R->>W: train 新 try / GPU ranks / 剩余步数 / prune_prompt
  W->>A: 启动新 Ray 集群并运行 optimize_with_alpa
  A-->>W: 每步计时与编译日志
  W-->>R: check 返回进度和时延
  R-->>S: 吞吐与完成或重提状态
```

| 审计问题 | 固定源码证据与结论 |
| --- | --- |
| 1. 调度结果怎样生成命令 | `CriusRuntime._schedule()` 调用 `scheduler.runtime_schedule()`，`_parse_sched_decision()` 比较旧的 `job_placement_table` 与调度后 `resource_alloc`。节点集合/节点数/每节点卡数变化导致 `IS_SUSPEND/IS_DISPATCH`，先 suspend 再 dispatch。仅替换同节点相同数量的 GPU rank 没有独立的主比较条件。[crius_runtime.py:424](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L424-L492) [crius_runtime.py:1176](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L1176-L1257) |
| 2. worker 和节点 | 节点映射来自调度的 GPU 分配。第一个节点成为 head，其余是 worker。以 head 的 GPU 类型作同型布局，结合 daemon 地址/端口和每个节点 GPU rank 生成 `/query/train` JSON。worker 设置可见卡并启动 Ray head 或 join，模型只在 head 启动入口。[crius_runtime.py:596](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L596-L713) [worker_runtime.py:350](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L350-L437) |
| 3. 计划切换 | 代码执行进程重启和新拓扑上的 Alpa 优化，参数包括模型、batch、剩余步数和可选 `prune_prompt`。旧新计划具体如何变化、是否真正完成切换，**UNKNOWN**。公开 Scheduler 决策里无可落地的 plan ID。[crius_runtime.py:626](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L626-L631) [worker_runtime.py:409](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L409-L429) |
| 4. 扩缩容重新编译 | 触发重启的扩缩容启动新 `try_idx`。`optimize_thr_with_alpa_enabled()` 新建 trainer，再在 `benchmark_pipeline()` 编译 Pipeshard executable。是否命中任何后端缓存、实际耗时，**UNKNOWN**。[crius_runtime.py:633](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L633-L635) [runtime_profiler.py:1760](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1760-L1817) [benchmark_parallel_utils.py:378](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/benchmark_parallel_utils.py#L378-L431) |
| 5. checkpoint | suspend 路径终止进程组并读取日志，传回计步和时延。没有观察到暂停保存、重启加载 checkpoint 内容的调用或路径参数。实际训练状态延续 **UNKNOWN**。[worker_runtime.py:195](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L195-L282) [worker_runtime.py:413](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L413-L427) |
| 6. 模型重新加载 | 重新调用 `prepare_flax_model()` 按模型选择并创建 trainer。Wide ResNet 路径构造 dummy batch 并初始化训练 state。进度计数延续由调度侧记录。恢复真实权重 **UNKNOWN**。[preprocess.py:148](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/preprocess.py#L148-L214) [wide_resnet_trainer.py:130](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/trainer/wide_resnet_trainer.py#L130-L158) [wide_resnet_trainer.py:357](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/trainer/wide_resnet_trainer.py#L357-L411) |
| 7. 参数重分布 | 新 executable 有自己的 stage 分区和参数规格。公开命令没有传旧布局、checkpoint ID 或状态流，不同版本 state 的迁移和兼容行为 **UNKNOWN**。[runtime_profiler.py:2129](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2129-L2153) [benchmark_parallel_utils.py:378](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/benchmark_parallel_utils.py#L378-L431) |
| 8. 失败回滚 | `_check_job()` 检测提前退出并标记 `IS_ERROR`，可经 `_resubmit_job()` 入队重试，重提作业下次可用 `prune_prompt=none`。保留旧 executable 或复原已撤销资源的事务性回滚 **UNKNOWN**。[crius_runtime.py:553](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L553-L594) [crius_runtime.py:1016](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L1016-L1078) |
| 9. 成本记录 | 编译侧测 stage construction/DP/compile/profile 分项，文件 `compile_time_<job_id>_<try_idx>.txt` 写 `stage-construction`。`/query/suspend` 和 `check` 读取计时/迭代计数，`RTEndEvent` 记录执行/剩余步数、平均迭代与 compilation time。旧资源元数据和新 quota 有不一致的源码 FIXME。[benchmark_parallel_utils.py:351](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/benchmark_parallel_utils.py#L351-L431) [worker_runtime.py:248](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L248-L276) [crius_runtime.py:830](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L830-L858) |
| 10. CPU 仿真成本 | 原 Scheduler 把 GPU 数乘模拟 reschedule 系数并截断，以 throughput 折减/债务跨轮推进。公开默认 pruning 10 s/卡，上限 40 s，非剪枝 150 s/卡，上限 600 s；`CKPT_RESUME_OVERHEAD=0`。这组常量表达模拟假设。A0.2 查询没有执行调度或应用该成本。[scheduler.py:348](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L348-L407) [macro_def.py:119](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L119-L132) |

## Progress Feedback

dispatch 的 `iter_num` 取 `remained_iter_num_table`。trainer 为每个 try 写迭代时长行。`/query/check` 轮询进程/日志状态；Runtime 用最近迭代秒值算 `batch_size / last_iter_time`，在 suspend/完成时扣已完成迭代，反馈结束或重提。`Job` 有资源、状态、剩余迭代等运行字段。以 GPU 分配与步数的调度进度作为证据时，模型 state 恢复仍须验证。[worker_runtime.py:92](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L92-L189) [crius_runtime.py:884](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L884-L1078) [job.py:93](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L93-L142) [job.py:240](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L240-L255)
