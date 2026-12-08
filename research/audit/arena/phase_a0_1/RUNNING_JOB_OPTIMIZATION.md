# 运行中作业优化

同轮同时到达与完成时，先完成回收和等待作业再试，后走新作业放置。升级在完成路径上有条件执行，也会在新作业放置后的末尾执行。无到达／完成的常规仿真轮执行进度与统计，通常没有一次重新全局放置。[轮内执行顺序 · scheduler.py:3462–3513](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3462-L3513) · [到达后的升级 · scheduler.py:3352–3357](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3352-L3357) · [完成后的优化 · scheduler.py:3362–3396](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3362-L3396)

~~~mermaid
flowchart TD
    A["运行作业剩余迭代归零"] --> B["标记 COMPLETED，进入 ended 队列"]
    B --> C["回收 GPU，更新 registry 和 decision queue"]
    C --> D["Introspective bubble migration"]
    D --> E["按 decision queue 重试 pending"]
    E --> F{"后续没有新的放置升级阶段"}
    F -->|是| G["对运行作业试探翻倍或同数量换型"]
    G --> H{"存在正增益候选"}
    H -->|是| I["apply_sched、更新 quota，再试"]
    I --> G
    H -->|否或达步数上限| J["消除不必要 suspend/resume"]
    F -->|否| J
~~~

| 执行阶段 | 调用者、输入 | 输出、状态与证据 |
| --- | --- | --- |
| _update_and_check_end → _end_job / _get_end_job_metrics | schedule，运行队列、实际 quota、画像时长、时间债务 | Job.update_remained_iter_num 扣除上一轮完成迭代；未偿债不推进；完成者进入 ended，JCT 为 global_timer − sub_time，等待时间另计。[_get_end_job_metrics · scheduler.py:423–445](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L423-L445) · [_end_job · scheduler.py:503–511](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L503-L511) · [完成检测 · scheduler.py:658–694](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L658-L694) · [剩余迭代更新 · job/job.py:249–255](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/job/job.py#L249-L255) |
| _release_resources_and_update_decision_queue | _optimize_running_jobs，ended/ERROR 作业及实际 Resources | 校验每个 GPU 的 owner，清空占用置 IDLE，移除 registry，机会作业完成时清理决策队列及 blocker 标签，apply_sched，返回已处理 ID。[提交回收 · scheduler.py:1260–1324](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1260-L1324) |
| _introspective_migration_search | 回收后的 CRS，现有跨节点作业 | 将作业自有/空闲 GPU 重新组织并比较，选择获益方案才改节点占用；资源回收和迁移是不同的提交动作。[候选、迭代、提交 · scheduler.py:1854–1991](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1854-L1991) |
| _pending_jobs_restart_trial | 更新后的 decision queue、pending、当前形状、迁移预算 | 遍历等待队列并缓存同模型与 batch 的失败；必要时取回 blocker 可用的低优先级投机槽位。把不冲突的投机状态恢复，冲突者从 RUNNING 回 PENDING，等待作业晋升 RUNNING，提交新 CRS 并刷新作业。上限 100 次。[可回收槽位与冲突识别 · scheduler.py:2579–2640](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2579-L2640) · [状态迁移 · scheduler.py:2642–2699](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2642-L2699) · [重试回路 · scheduler.py:2716–2848](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2716-L2848) · [上限 · macro/macro_def.py:112–118](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L112-L118) |
| _running_jobs_upgrade_trial → _job_upgrade_search | 完成阶段或到达阶段，运行作业、同型空闲供给、画像和迁移预算 | 对当前作业在 CRS 副本上先清老位置。枚举同数量其他 GPU 类型和原类型数量翻倍，各自放置后计算目标作业 throughput 差。没有正收益即失败；外层全队列选最大正增益并复查可行，提交一步后重算，最多 10 步。[单作业升级 · scheduler.py:2912–3010](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2912-L3010) · [全队列选择与提交 · scheduler.py:3012–3106](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3012-L3106) · [卡数与步数常量 · macro/macro_def.py:106–118](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L106-L118) |
| _eliminate_unnecessary_suspend_resume | 到达/完成优化末尾，前后 CRS | 尝试将同型、同 locality 的作业恢复到不需要重启的位置，最终差分数与每一步 apply_sched 次数可以不同。[位置复原与提交 · scheduler.py:768–862](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L768-L862) · [重调度计数 · scheduler.py:3503–3513](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3503-L3513) |

GPU 类型的升级与降级按画像收益和节点可行性判定；_job_upgrade_search 遍历其他支持类型，未按设备名或价格限制单向变化。完成时取正增益，入队救援则可以因接纳目标作业而接受其他作业的负增益。运行时会把逻辑 CRS 变化转换成真实 suspend/resume/dispatch，但这一步未在 CPU 仿真执行。[换型正收益候选 · scheduler.py:2938–2973](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2938-L2973) · [压缩／重放置时换型 · scheduler.py:2208–2367](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2208-L2367) · [解析调度决策 · runtime/crius_runtime.py:274–497](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L274-L497)
