# H3.1 对照能力及共同执行边界

| 系统 | 共同模式实际决策 | 资源准入与反馈 | 当前受限维度 |
| --- | --- | --- | --- |
| HERA H2.10 | `ScalableScheduler` 在允许菜单内并行比较不同计划及具体 GPU／节点，使用原 H2.10 权重与预算。 | 现有逐域硬门和原子账本。需求预测仅见当前视图。 | 本共同实验固定 SKU、形状及非抢占语义。六计划模式额外有两条合成 lean。 |
| Rubick 官方策略＋有界回退 | 调用 `MorphlingPolicy.optimize()`。共享 provider 按各 workload batch 和精确时延填充普通 `[g][1][0]` 切片。固定顺序回退在原提案之后检查。 | 原提案与回退都经共享硬门；回读实际 lease 和已推进步数，下一轮只反馈已接受的资源。 | 只暴露同节点 1/2 GPU，各有一个 CPU 画像索引、一个带宽档和一条执行计划。无 lean 档。负索引、零与超出两卡的饱和值是接口哨兵。CPU 会计单位 500m 与画像索引 1 分开。 |
| Arena-Crius-admission | 对每个允许卡数调用官方 `Scheduler._fit_one_job()`。保留原生 `_migration_search()`、`_is_alloc_feasible()`、`_get_delta_thr()` 与 `_place_job()`。每个形状保留一条原生提案，按原生结构化收益排序。 | 通过共享 provider 回答原生 optimal 查询。按原生收益顺序试共享硬门，只提交第一条可行的原生放置。下一次 CRS 从实际 GPU owners 生成。 | migration 全局和局部预算均为 0。适配器禁用需要改变运行中作业配额的 downgrade 分支。仅单节点公开形状，每形状一个原生节点提案，无 lean 或独立 CPU/RAM 调优。 |

Arena 适配器对每个新作业的允许形状分别构造原生 Job 和 ResourceQuota，并把账本只读快照转换为 CRS。若出现在运行中作业上的 GPU 归属改变，提案标记 `REJECTED_RUNNING_CHANGE`。原生函数的源码散列、迁移预算、命中／出视图查询、每形状原始提案、硬门检查和最终已提交计划保留在逐轮 JSON。官方 `schedule()` 的原生 300 秒时钟没有进入共同执行器。H2.9.1 的 Arena 原生模式仍由原独立 adapter 提供，包含原生事件时序和更广的弹性策略范围。[Arena 调用实现](../../../../adapters/arena_admission.py) · [官方固定源码](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3116)

Rubick 投影沿用 H2.10 外部回退的每作业 6 个候选、每轮 24 次检查和 8 ms 协作式计时。原始策略处理 GPU 配置，外部共享门按精确 GPU 数和节点检查 CPU、RAM、VRAM。接受后用其真的启动计划与资源重建 `previous`，拒绝者留在待调度名单。Arena 按到达先后试原生提案，Rubick 使用原生批量提案顺序。两者都保留运行中 lease。对照涵盖这两个明确的受限接口。[Rubick 公共投影](../../../../adapters/rubick.py) · [Rubick 官方固定策略](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L18)

共享执行器在同一模拟时刻先处理完成与释放，再处理到达，最后做准入。实际提交才安排完成事件，时间为开始加 optimizer steps × 计划秒值。没有通过硬门的提案无法推进工作。HERA 预算耗尽时，等待作业保留，并可在正延迟的有限重试事件中重评。缺少后续工作时分别记录上限、静态不可行或尚未获准，未完成队列不输出完整集合 JCT。回放中的最大重试次数和 delay 来自冻结合同。[共享执行循环](../../../../experiments/hera/h2_9_2/resource_replay.py)
