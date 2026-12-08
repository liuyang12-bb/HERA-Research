# 多资源性能模型

设计对象为 `T_iter = f(GPU, Plan, CPU, RAM, PCIe, Network, Placement; Workload, Interference)`，输出每 optimizer step 的秒数、可用区间、失败/未知状态。相同训练语义下 `throughput = global_batch_samples / T_iter`。允许改 batch 的性能比较需独立 goodput/收敛证据。本设计只有公式和接口，参数来自公开记录或后续标定。

| 因素 | 容量准入项 | 性能变量/干扰 | 公开证据与待测 |
| --- | --- | --- | --- |
| GPU execution | GPU SKU、物理 slots、每卡 VRAM 上界 | kernel/算子关键路径、stage load、微批 bubbles，跨租户算力时隙/显存带宽 | Arena 有端到端时间、部分 comp/comm 分量和显存 gate，Rubick 有公开预测与历史模型系数。完整 plan-specific per-rank kernel、实际显存峰值需补。 |
| CPU optimizer | 核/millicores、可用 cpuset、CPU affinity | 每步 CPU 时间、线程→有效服务率、cache/NUMA、CFS 配额与超售负载 | Rubick 有 CPU 线程敏感性和 Offload 模型，HERA 必须测具体 optimizer shard、CPU-s、拓扑与并发。 |
| Data pipeline | worker quota、prefetch/pinned buffer 容量、输入 I/O | preprocessing 与 GPU 等待输入的同步概率、缓存冷热状态、存储/CPU 竞争 | 无同 Arena/Rubick plan 可拼接的阶段计量。需要采样生产速度和队列空档。 |
| Host RAM | 各 NUMA node 的 resident/peak/pinned bytes、共享缓冲去重 | 内存压力导致 page fault 或缓存失效，容量本身不能线性换算吞吐 | 公开默认请求或模型配置仅作证据输入；逐节点/阶段 RSS 峰值和 remote NUMA 成本待测。 |
| PCIe | root/shared switch/方向保留量（仅在可实施时） | 传输量/有效吞吐，H2D/D2H 重叠与其它作业 root 时隙争用 | Rubick 有按 B_pcie 的估计与 offload 机制，Arena 无同 plan CPU offload 标定，需拓扑、双向实际量/时差。 |
| GPU fabric 与网络 | 同 GPU mesh 可达性、链路共享域、可保留带宽 | collective/p2p 数据量、路径拥塞、oversubscription、通信流水 overlap | Arena 有部分 GPU 通信表及估计，Rubick DP 非零 network 档折成常数。需计划映射路径及并发配置的测量。 |
| NUMA 与共置 | placement 可达性、policy、内存域和设备 root 的硬关联 | 远端访问比例、DRAM/PCIe/fabric 的争用，拉低时延分位数 | 同型号单次吞吐不能代表其它 colocations。缺并发签名就标域外。 |

[R0 性能公式](../../audit/rubick/PERFORMANCE_MODEL.md) · [R0 Offload](../../audit/rubick/OFFLOAD_MODEL.md) · [A0.2 数据流](../../audit/arena/phase_a0_2/AP_EXECUTION_PIPELINE.md)

## 关键路径与重叠

- 将一个稳定步展开为每阶段的 FWD/BWD/update、输入准备、gradient collective、activation p2p、Offload H2D/D2H、CPU update、GPU/host sync 和边界事件。`DAG(Plan,Placement)` 表示依赖关系；独立节点允许重叠。共用 GPU stream、copy engine/PCIe root、内存控制器和物理网络路径的事件共享各自服务曲线和容量预算。
- 校准后，离线回放可以用 `start(v)=max(max_{u→v} finish(u), first_reservable_slot(v))`；`finish=start+duration(v)`。`T_iter` 为所有 rank 的 optimizer commit 屏障到稳态步首的跨度。预取跨步允许通过连续多个 optimizer steps warmup 后取稳态观察窗。流水线填充/排空、启动和 reconfiguration 停时分开计。
- 对已经测到可并行的一个 A/B block，可用 `a+b−ρ·min(a,b)`，`ρ∈[0,1]` 由同域时序识别；独立且容量足够时等于 max，资源竞争或依赖串行时退化到查实的无重叠段。多个 stage 的这类块不能重复扣重叠。不能根据端到端标量拆出未观察的组件。
- 如果只有已有端到端 time row，保留 exact condition 的整体预测；如果仅有组件时间和依赖，依赖图最长路可作时长下界，串行可执行且服务率相同才可作上界。缺关键组件、干扰域或可信资源保证时标 `UNKNOWN`，不能为缺失配置假定线性性能曲线。容量未知不受任何端到端估计解除。
- 干扰校准以同 node socket/DRAM/PCIe root、同 GPU/stream、同网络路径的可观测并发为键。只有独占隔离证明或有效域内已知并发，才给置信区间。已知 best-effort 路径可保留证据并标条件预测，无可兑现 SLA 时不用于超额承诺。

## 安排决策

先用容量、拓扑和峰值过滤候选。给每个可比预测记录精确绑定、已观察负载、模型 revision、均值/分位与区间语义。用保守时间上界做 SLA 抉择；在没有受信上界时标记待验证。性能增益和迁移停顿的收益比较只在同一工作量与同一可信域内成立。[标定计划](EVIDENCE_AND_CALIBRATION_PLAN.md)
