# 新作业放置

入口 _fit_new_jobs 由到达事件触发。它从原始请求开始，按 FIFO 逐个拿最新 CRS。新作业可在更早等待作业之后投机启动。正向提交落到 ResourceInterface，Job 的真实配额由提交后的 CRS 回读。[_fit_new_jobs · scheduler.py:3254–3346](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3254-L3346) · [_update_run_jobs · scheduler.py:599–633](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L599-L633)

~~~mermaid
flowchart TD
    N["INIT_READY FIFO"] --> C["读取 CRS 与请求 type/count"]
    C --> P["按最优均匀 locality 查画像"]
    P --> B["空节点优先、同节点 bubble、RHD、放宽 locality"]
    B --> S{"可行且未放宽"}
    S -->|是| K["采用直接方案"]
    S -->|否| H["有界搜索：缩容／换型后重试放置"]
    H --> F{"存在可行计划"}
    F -->|是| G["取最大结构化边际收益"]
    F -->|否| W["PENDING 与 decision queue"]
    K --> E["apply_sched 后刷新配额"]
    G --> E
    E --> U["升级试探，消除不必要的节点移动"]
~~~

| 路径与调用者 | 输入与判断 | 输出、状态与证据 |
| --- | --- | --- |
| _fit_new_jobs → _fit_one_job | Job 请求、CRS、迁移步数；若配置了 prepend_profile_overhead，预处理先进入画像等待队列 | _fit_one_job 返回 feasible、decision CRS、剩余全局预算；不直接写在线节点，耗时进入 job_sched_overhead_table。[候选结构与初始迁移 · scheduler.py:3116–3150](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3116-L3150) · [返回契约 · scheduler.py:3245–3252](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3245-L3252) · [画像分流与调用 · scheduler.py:3280–3306](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3280-L3306) |
| _migration_search → _migration_search_internal | 初始 type/count；_get_best_locality 用每节点卡上限、旧 locality 和预算形成均匀形状 | 先检查该形状的画像，先找全空节点，再找满足的单个部分占用节点；不足时做有界 RHD，再尝试 relaxed locality。GPU 位置通过 _place_job 写候选 CRS。[_get_best_locality · scheduler.py:471–488](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L471-L488) · [放置主干 · scheduler.py:1653–1794](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1653-L1794) · [迁移返回与增量 · scheduler.py:1796–1852](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1796-L1852) |
| _job_downgrade_search ← _fit_one_job | 直接放置失败或只有 relaxed 方案时进入。仿真按运行作业数选择 3 层或 2 层，Runtime 默认 4，环境变量可覆盖。每个分支有独立 CRS、目标作业和累积收益 | 当前层针对已存在的 GPU 型号产生 shrink 分支和 HTC 分支；找得到的新方案还需检查修改历史的画像可行性，失败或 relaxed 分支可继续扩展。原本可行的 relaxed 方案也参与比较。[候选生成与选优 · scheduler.py:3151–3225](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3151-L3225) · [可行性与有界 BFS · scheduler.py:2370–2573](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2370-L2573) |
| _place_job ← 放置、迁移 | 已选节点、目标数量或覆盖参数、临时 CRS。每个节点选空 slot 或目标已经使用的 slot | 先收集全部节点足量的 slot，缺一即返回 False。成功后重着色为 USED，jobs share 节点但单个 slot 只有一个 used_job_id。[_place_job · scheduler.py:1351–1416](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1351-L1416) |
| _fit_new_jobs → apply_sched/_update_run_jobs | 上一步获选的可行 CRS，通用模式允许投机。当 disable_opportunistic 开启且同型已有 pending 时拒绝该投机放置 | 成功者从 INIT_READY 转 RUNNING；在决策队列有更早等待者时记 opportunism，并重标记早期 blocker。失败者转 PENDING，保留再试机会。[确认、状态与后续升级 · scheduler.py:3300–3357](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3300-L3357) |

目标作业原始请求既是第一候选，也可在降级分支被修改。Shrink 候选可挑中本作业或其他作业，卡数对半；HTC 保留数量并更换同型资源分组，可挑目标或当前型的已分配作业。比较采用严格大于，先出现且同分的方案保留；候选的数值相对收益来自新旧画像吞吐之差与放置带来的增量。这里没有枚举全部 cluster placement 的全局联合求解。[缩容候选 · scheduler.py:2032–2188](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2032-L2188) · [HTC 候选与分支收益 · scheduler.py:2208–2367](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2208-L2367) · [严格比较与直接接受 · scheduler.py:3195–3233](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3195-L3233)
