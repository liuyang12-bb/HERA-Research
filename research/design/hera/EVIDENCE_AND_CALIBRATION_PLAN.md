# 证据与标定计划

## 现有可读证据

| 数据 | 可直接读出的键和值 | 仍需校准 |
| --- | --- | --- |
| Arena 发布 `optimal` | model/size/batch + GPU type/节点形状的标量。可记录原版 fallback 执行路径，不能还原最优计划。 | 完整 PP partition/mesh/后端配置及每计划主机资源。 |
| Arena `estimate_all` | 2,054 条有限正值，覆盖 GPU 型号、数量、节点/卡数、uniform PP/DP/MP、估计时间。摄取保留重复冲突和失败。 | 真实 layer/rank plan ID，跨 GPU 的独立校准，运行态 CPU/RAM 和干扰。 |
| Arena tuning 与 ground truth | 156 条调优字符串、有少量带指定并行度的端到端测量。 | 可确定的计时/计划 join、Host memory、NUMA 和 runtime transition。 |
| Rubick | 539 条 placement 行、37 条校准行。LLaMA-2-7B 的特定线程点与计划有历史测量，预测模型可重放。普通 trace 无逐行 GPU SKU/RAM 峰值。 | HERA/Arena 的不同 backend、CPU 核数单位映射、逐节点 RAM、实际 PCIe/DRAM 模型。 |
| 资源配置或源码规则 | DeepSpeed Offload target/pinned、模型张量分片与显存门槛、Pod default requests、预设延迟。 | 前两项是机制线索，后两项是配置/设计假设。都需要独立测量作为需求证据。 |

[Arena 画像清点](../../audit/arena/phase_a0_2/AP_PROFILE_INVENTORY.md) · [Rubick 数据审计](../../audit/rubick/DATASET_AUDIT.md)

## H2 优先采样

1. 按相同工作负载/优化语义，选择有真实训练入口的同型 GPU 计划。先挑 GPU-only DP 或三维计划与一个可复验的 CPU-sensitive Offload 对照。明确 hardware (SKU/VRAM/CPU/SMT/socket/NUMA/PCIe/fabric)、backend、软件构建、每个 rank/NUMA 的初始化与稳态映射。记录运行命令与输入摘要。
2. 每个实测 GPU SKU 单独对基准和可用计划测量。优先在同节点和跨节点的代表布局、同一计划的已知 threads 选项、RAM 预算和 DRAM/PCIe root 差异上逐步加点。用粗采样定位拐点，再补 CPU quota、rank 数和 NUMA 交互的稀疏设计；测得节点容量与执行需求分别入账。
3. CPU 用 cgroup/进程 CPU-s 和 cpuset/thread 记录服务曲线；数据管道用准确的队列等待和 I/O；Host RAM 按 job/rank/node/NUMA 和初始化、稳态、迁移阶段记录峰值与驻留/pinned/共享缓冲。GPU 用每卡高水位和 kernel/collective timeline。PCIe 记 root、方向、bytes/Bps，网络记路径、流并发和持续窗口。
4. 同域重测独占与共置、冷热缓存、不同 CPU numa 绑定、staging 传输和恢复。绝对性能测量要记录采样窗口、warmup、重复次数、误差和失败状态，保留每次原始记录。优先报告稳态和尾时延；容量认证必须包含场景可执行约束、观测覆盖和安全裕量，少量样本的 P95 不当硬上界。
5. 收集 old/new plan 有向对，记录阶段时延、重叠、额外峰值、checkpoint 格式、实际 bytes、掉队/回滚。对真实切换做步数、optimizer/RNG/data offsets 与损失曲线一致性验证。迁移窗口可能同时持有旧/新与 buffer；逐节点/每卡/链路观察峰值。
6. 固定训练条件下把保留验证集按模型、SKU 和拓扑拆开，测预测 MAE/相对误差与区间覆盖率。考察错误准入/错判不可行、未知率和性能排序置信区间；如果出了已校准域，结果显式降级，不做外推。

优先级是先获得一个 CPU 档位改选的反例对应的实测主机 footprint，再获得同一工作负载的至少两种 GPU SKU/两类拓扑相同身份的配对点，然后验证完整 transition。H1 的公开录放可以验筛选语义，不能代替以上采样。[最小验证](MINIMAL_VALIDATION.md)
