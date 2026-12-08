# GPU 节点放置审计

~~~mermaid
flowchart LR
    Q["Job quota: type, count, locality"] --> V["画像可行性与空闲 GPU 供给"]
    N["Node pool: 设备列表与 owner"] --> C["CRS: node → GPU → type/status/owner"]
    C --> V
    V --> P["同型节点、均匀 per-node quota"]
    P --> T["候选 CRS: 直接 / RHD / relaxed"]
    T --> D["ResourceInterface.apply_sched"]
    D --> N
    D --> R["回读 Resources 与 ResourceQuota"]
    R -. "Runtime 解析节点分配" .-> X["物理 GPU rank、Ray 端口与 worker"]
~~~

| 决策 | 输入与调用关系 | 输出／状态 |
| --- | --- | --- |
| _get_best_locality | 输入 gpu_num、gpu_type、prev_locality 和 local_mgrt_num。Scheduler 多个放置函数把该输出传给画像 | 单节点 [n]；多节点 [cap]×节点数；带原位限制时 per-node 为 old_per_node×(budget+1) 的均匀形状回退。支持配置按 2 的幂组织；这里用整数除法构造列表。[locality · scheduler.py:471–488](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L471-L488) · [数量与时钟 · macro/macro_def.py:98–112](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/macro/macro_def.py#L98-L112) |
| _sort_partial_occ_nodes 与 _migration_search_internal | node_pool 型号过滤；每节点空 slot 数；按模型/卡数/locality 查画像 | 空节点先选，随后部分占用节点按空闲数降序；碎片时 RHD 重新分布，再尝试更窄的 per-node quota、更多节点。候选阶段操作 CRS 副本。[空闲簇 · scheduler.py:982–1024](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L982-L1024) · [放宽/整理/正常放置 · scheduler.py:1599–1794](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1599-L1794) |
| _place_job | 暂定的节点 ID 列表、count、CRS。至少符合相同 per-node quota，节点数与 per-node quota 为 2 的幂（fake job 出现时有特殊处理） | 每节点从可用 slots 按遍历顺序取 quota。成功才修改整个候选表中相关 owner，失败返回 False。没有单节点内 NVLink 或相邻 GPU slot 限制。[槽位选择 · scheduler.py:1351–1416](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1351-L1416) |
| apply_sched → _update_run_jobs | 被选中的全量 CRS 快照 | 写 GPU 状态/owner，扫描所有节点定位每个 Job，同型且均匀约束由断言维护。读法为 “一个作业可跨多个均匀同型节点”，而非 “一个作业可以混用多个 GPU 型号”。[提交 · resources/resource_interface.py:45–65](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/resource_interface.py#L45-L65) · [配额同步 · scheduler.py:599–633](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L599-L633) |
| _release_resources_and_update_decision_queue | finished/ERROR 的 job.resource_alloc 真实映射 | 校验 owner 后清空 IDLE，提交；后续 block 重新尝试，新作业或运行作业可使用释放后的槽位。在仿真有独立的 opportunity 撤回。[释放与队列清理 · scheduler.py:1260–1324](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1260-L1324) · [等待作业再分配 · scheduler.py:2782–2847](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L2782-L2847) |
| Runtime._schedule → _dispatch_job | 逻辑 placement / CRS 差分；Runtime 持有物理 rank 状态 | suspend 后回收 rank/端口，为同一节点选择空 rank 并启动 Worker。这一层的 rank 可不同于逻辑 GPU alias 的表现。[同步真实派发 · runtime/crius_runtime.py:1222–1298](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L1222-L1298) · [映射设备形状 · runtime/crius_runtime.py:596–631](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_runtime.py#L596-L631) |

硬件限制边界。代码的 forbid_cross_nodes_gpu_type 列出例外，但在当前调度器的 relaxed 和升级候选中相关判断处于注释，不能声称它提供可靠的跨节点互联检查。运行证据只能证明 A10/A40 的本次仿真布局。[静态例外 · resources/hardware_specs.py:53–56](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/resources/hardware_specs.py#L53-L56) · [注释的跨节点约束 · scheduler.py:1602–1618](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L1602-L1618) · [升级路径示例 · scheduler.py:3053–3061](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/scheduler.py#L3053-L3061)
