# 弹性重配置状态机

H1 将更换 GPU 集合/SKU/数量、stage 划分、ZeRO/Offload、CPU/RAM、NUMA/PCIe 或节点绑定统一表示为有向 old/new BindingID 与 PlacementID。事务键为 `(job_id,old_generation,new_generation,attempt_id)`，每个回执和资源凭证携带此键。候选生成和实际提交间有并发容量竞争，必须重查账本。

```mermaid
stateDiagram-v2
  [*] --> OldPlan
  OldPlan --> NewCandidate
  NewCandidate --> OldPlan: infeasible or unknown
  NewCandidate --> Reserved: compare and reserve
  Reserved --> Checkpointed: freeze at step boundary
  Checkpointed --> Reconfiguring: restore and configure
  Reconfiguring --> Acked: verify target manifest
  Acked --> Committed: compare and swap generation
  Committed --> OldReleased: old owner exit acknowledged
  Reserved --> Rollback: timeout or failure
  Checkpointed --> Rollback: timeout or failure
  Reconfiguring --> Rollback: timeout or failure
  Acked --> Rollback: conflict before commit
  Rollback --> OldPlan: abort target then restore old
  Rollback --> Recovery: old owner unresolved
  OldReleased --> [*]
```

| 状态 | 执行条件和结果 |
| --- | --- |
| Old Plan、New Candidate | incumbent 带当前资源凭证。候选版本需具备精确 GPU/host/resource/placement 与可比较收益证据。冷启动与同 plan 调整也经过同一资源关口。 |
| Resource Reservation | 检查计划依赖/支持的 checkpoint 格式、节点版本和拓扑快照。Gang 一次预留新资源及每阶段增量。保留旧 plan，禁止把预计释放当可用。缺必需过渡包络时放弃切换。 |
| Checkpoint | 旧 generation 停在 optimizer 安全步边界，记录权重、优化器、学习率、RNG、data cursor、步数、框架/精度/分片格式与 checksums。纯 CPU quota 原位重设可使用经证实的 quiesce 路径，仍需具有旧状态可恢复性。 |
| Reconfiguration | 按目标 rank 对应改 GPU、进程亲和与 cgroup/NUMA 配置，加载/迁移/重分布并编译。GPU SKU 更换需要内核和 dtype 支持；切换 Offload 模式要有 optimizer-state 转换证据。 |
| Runtime Acknowledgement | 收集所有 rank/worker 的 target digest、cpuset/NUMA/ranks、模型和 optimizer step、checkpoint 校验及健康回执。target 尚不能对外推进正式训练进度。验证不足或到期转回滚。 |
| Commit | 使用持久日志与原子 compare-and-swap，把唯一 active generation 从旧变新，fence 旧 worker，继承认证进度。读回持久状态确认是否已提交。 |
| Release Old Resources | 旧 owner 已退出或隔离后释放旧预留和增量。幂等记录释放，回执缺失则保留资源并协调，不以 lease 到期直接回收仍可能活跃的资源。 |

## 峰值、恢复与幂等

- 对每个具体域 `d` 和提交阶段 `w`，计算 `peak[d,w] = max_t(old_live[d,t]+new_live[d,t]+staging[d,t])`。相同 GPU slot 或已保持的共享 buffer 只有在 runtime 证明流程与所有权复用时去重。每卡显存、NUMA RAM、page cache/pinned、带宽和临时 scratch 各自约束。无法表达连续时单独预留更保守的分段上界，使用已测重叠才降成本。
- commit 前失败，禁止新的 generation 写进度，清理用户态新 worker，确认退出后释放备选及增量。旧凭证已保留，可从校验快照恢复；若旧资源也故障或状态不可判定，进入 Recovery，记录原因并隔离/等待对账。commit 后失败以新事务选择恢复方案，不能盲降旧 generation 或复活旧 runtime。
- Controller 重启从 durable commit record、资源账本和 runtime epoch 对账。相同 attempt 的重复 reserve/checkpoint/ACK/release 保持幂等。硬隔离失败时冻结属主，直到确认只有一个写者。有状态恢复需要对 optimizer/RNG/data offsets 与黄金训练轨迹比对。
- 收益计算使用 outage 上界和 warmup/临时峰值，不在未知时套 Arena 的 reschedule 常量或 Rubick 260 s。设置最小改善、cooldown 和单位窗口切换预算，减少收益被停顿抵消与反复振荡。[过渡计量](EVIDENCE_AND_CALIBRATION_PLAN.md)

## 复用与改写

Arena 可复用事件边界、GPU slot/拓扑配置的字段含义、Runtime suspend/dispatch 控制流与进度日志；R0 可参考 placement→rank 配置与 Controller restart/remaining-step 状态。公开代码均需重新验证真正的 checkpoint、完整 plan 恢复和账本约束。HERA 自建资源凭证、三类资源及 topology 原子校验、状态转换与 ACK/fencing/恢复对账。Suika 的增量 D2D 重新部署已有先例，未来有可验证 backend 和额外峰值数据才接入。[Arena Runtime](../../audit/arena/phase_a0_2/RUNTIME_RECONFIGURATION_AUDIT.md) · [Rubick 重配置](../../audit/rubick/RECONFIGURATION.md) · [Suika `3.3](https://qzweng.github.io/assets/pdf/2026.EuroSys-Suika-Wang.pdf#page=9)
