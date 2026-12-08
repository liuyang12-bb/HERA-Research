# 事件驱动联合调度

## 调度轮

`Scheduler.schedule(snapshot, jobs, candidates)` 按输入作业顺序扫描。传入快照必须等于账本当前快照。每个待处理作业读取最新 generation，看到本轮前面作业的预留和提交。候选池只存物理候选；`CandidateEvaluation` 用统一检查器计算当前 `PASS`、`FAIL` 或 `UNKNOWN`，并单独记录 GPU 可见性。策略只排序这批已有评估，返回伪造或重复评估会被拒绝。

选择到合格项后调用 `reserve(candidate, generation)`，由 H2.1 再次检查资源，随后 `commit(lease_id)`。过期 generation 和其他预留错误返回 `RETRY`；待处理作业可在后续轮重新检查。提交前异常会回滚预留并向调用者传播。准入以 `PASS` 且有可用迭代时间为前提。H2.1 的单进程锁、审计与最终账本校验负责 GPU、CPU、RAM、VRAM 和链路的原子性。

## 联合评分

联合策略只给合格候选评分。对同一作业规定相同全局 optimizer-step batch。设评分窗口为 `H` 秒，候选迭代时间为 `T` 秒，剩余工作为 `S` 个 optimizer steps：

```text
progress = min(1, H / T / S)
score = progress - CPU_cost - RAM_cost - bandwidth_cost - frag_cost - reconfiguration_cost
```

| 项 | 计算 |
| --- | --- |
| Progress | 预计窗口内完成的作业进度比例，范围 0–1 |
| CPU cost | CPU 权重 × 各占用节点的新增 mCPU / 节点已认证总 mCPU，再求和 |
| RAM cost | RAM 权重 × 各占用节点的新增 Host RAM bytes / 节点已认证总 Host RAM bytes，再求和 |
| Bandwidth cost | 链路权重 × 各绑定共享池的新增 bytes/s / 认证容量 bytes/s，再求和 |
| Fragmentation cost | 碎片权重 × 新失去的、原本可放置的需求类别权重 / 试放前的已知类别权重 |
| Reconfiguration cost | 首次放置为 0 |

分项均无量纲。CPU/RAM 只在费用中按节点父池记一次，NUMA 子池仍参与硬约束和碎片检查。多节点和多链路的费用和可能超过单一节点的比例。分数相同时依次比较迭代时间、GPU 数、SKU、物理放置键和 Candidate ID。固定 [配置](../../../../experiments/hera/h2_2/policy_weights.json) 在回放前设定，所有试验共用。它使用 4 秒窗口和 CPU 0.15、RAM 0.20、带宽 0.05、碎片 0.75、重配置 0。

## 事件与时序

`JobSubmit` 生成候选并入 FIFO 等待队列。`SchedulingRound` 在同一时间点合并，逐一准入可运行作业。带可信模拟执行时间的作业按迭代时间 × 剩余步数生成 `JobComplete`，再触发所有者匹配的 `ResourceRelease` 和下一轮。事件同一时刻按完成 → 释放 → 提交 → 调度顺序处理，同类事件保留入队顺序。窗口边界上的事件会处理。估计画像可提供排序输入；CPU-only 回放自动完成事件仅使用 `EXACT` 或 `MEASURED` 的已绑定时间。合成时间的 EXACT 状态只对 fixture 约定成立。

## 碎片及复杂度

以固定、事先给定的需求类别池为探针。对每个类别，任一替代放置通过即为可放；全部明确失败为阻塞；其余情况为未知。观测碎片为阻塞类别权重除以已知类别权重，分母为零时留空。对每个评分候选，用从原快照创建的私有 H2.1 账本试预留，计算原可放类别的损失。类别池的可行性由 GPU SKU 槽位、节点 CPU/RAM、NUMA、共享链路和 gang 共同决定；分类权重以每个探针类别 1 为默认。保留各节点和链路的剩余量有助于解释碎片变动。

设候选数 K，单次可行性成本 F，固定需求池共 D 个替代放置。共享评估约 O(KF)；GPUOnly/Sequential 排序至多 O(K log K)；Joint 额外做约 O(KDF) 的试放后评估及账本拷贝。这里采用有限贪心和 FIFO 扫描，等待中的困难作业允许被后续可部署作业越过，未实现跨作业公平权重。
