# 独立 HERA 模拟器设计

`hera_sim.run` 只依赖标准库和 `hera/`。用户提供 JSON workload、cluster 与运行配置。文件转换为现有 WorkloadFingerprint、ExecutionPlan、CandidateCatalog 与 ResourceSnapshot。调度适配器把已到达的作业提交给 ScalableScheduler，后者在 IndexedResourceLedger 上原子提交具体租约。

```mermaid
flowchart TD
    I[读取 workload、cluster 和 config] --> E[事件堆推进至下一模拟时间]
    E --> C[处理完成事件并释放原租约]
    C --> A[提交同刻新到达和到期重试]
    A --> S[一次调度触发]
    S --> P[ScalableScheduler 枚举、排序和选择候选配置]
    P --> G[IndexedResourceLedger 校验并原子提交]
    G --> R[按实际租约登记作业启动和占用]
    R --> F[剩余步数乘该计划步时生成完成事件]
    F --> E
    E --> O[完整作业集、时间线、预约积分和账本验证]
```

事件顺序按 `(timestamp, event_priority, sequence_id)`。同刻先完成和释放，随后按输入顺序提交到达、处理有效的重试、触发一次调度，最后登记通过硬门的启动。正延迟重试与无进展上限独立于确定性队列扫过未访问窗口。最后一个作业的资源释放结束本轮模拟，作废的重试事件不向后推长观察时间。达到 horizon 或失去可推进事件时，所有未来、等待和运行条目继续保留，完整 JCT 指标为 UNKNOWN。

事件循环以单调模拟时间为准。CPU-only 执行采用计划绑定的 `optimizer_steps × seconds_per_step`。运行中的进度可按该速率读出，提交步数与结束时剩余步数分别保存。具备多 GPU 步时和资源证据的作业可选择 1 卡或多卡及跨节点 gang。每个作业当前只使用同一 SKU，无运行中重配置。异构 GPU 描述的是集群可提供多种 SKU，不为同作业混用不同 SKU 的未知组合创建数据。

集群支持逐节点 CPU millicores、Host RAM bytes、逐设备 VRAM bytes、可选父级 CPU 预约池、NUMA 和共享 PCIe/网络域。统一硬门处理这些容量与需求。未知字段不参加可部署提交。所有指标以实际提交 lease 的 claims 更新，与最终账本核对。带宽与 NUMA claim 原样输出。CPU/Host RAM 用节点级占用，避免 NUMA 重复计数。GPU、物理 CPU、父域和 RAM 占用均是容量时间意义的持有比例。调度墙钟与仿真计时分开。峰值内存是进程生命周期 resident high-water，包含解释器、依赖和适配器。

控制实验的原生策略通过单独的实验桥接模块接收同一事件触发，共用硬门和进度推进。Arena/Rubick 原生模拟器在独立进程执行，各自使用其时间推进和性能模型。 [现有模块审计](ARCHITECTURE_AUDIT.md)
