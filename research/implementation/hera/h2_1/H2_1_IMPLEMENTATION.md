# HERA H2.1 实现记录

H2.1 是 CPU-only 数据与资源准入原型。它从 H1 的 `50857b9bc969dc051f404a51990f4d2edea51ab4` 建立 `codex/hera-h2-1-resource-ledger`。Arena 固定为 `87b09e9109158e351803a940ef089b75d581485a`，Rubick 固定为 `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`。[H1 统一模型](../../../design/hera/UNIFIED_RESOURCE_MODEL.md)

| 模块 | 入口与职责 |
| --- | --- |
| `hera.models` | 数据类、证据状态、单位、工作负载与计划身份，显式物理 placement 和绑定资源要求 |
| `hera.resources` | `ResourceSnapshot` 与硬件/容量域；纯函数 `check_candidate_feasibility(candidate, snapshot)` |
| `hera.ledger` | `NodeResourceLedger` 的预留、提交、按 owner 释放、按 lease 回滚和内存审核日志 |
| `hera.profiles` | Arena 和 Rubick 两个只读 Adapter、独立来源的 `CandidateProfile` |
| `tests/hera` 与 `experiments/hera/h2_1` | 单元测试及真实公开画像查询和归档输出 |

[模型](../../../../hera/models/) · [账本](../../../../hera/ledger/ledger.py) · [逐域检查](../../../../hera/resources/feasibility.py) · [画像读取](../../../../hera/profiles/adapters.py)

## 数据契约

结构字段是带类型和版本的标识，不具有计量单位。它们通过直接的 `EvidenceSource`、所属 inventory 或所属计划/placement 继承来源。所有数值证据以 `ResourceEvidence(unit,status,source,value,certified_lower,certified_upper,reason,version)` 表达。`EvidenceSource` 保存系统、版本、定位和原始字符串查询键。缺值状态必须给理由，且 value/bounds 为空。

| 对象 | 类型、单位、作用域 | 来源、版本与缺值 |
| --- | --- | --- |
| `WorkloadFingerprint` | model revision、graph SHA256、input、dtype、optimizer 和训练语义标识均为字符串。job 级确定性摘要 | 字段来自编译/提交清单。完整身份必需，source 和版本不参与跨来源自动合并 |
| `Job` | 唯一字符串 `job_id` 同时是 owner。剩余步数为非负整数 optimizer steps | 提交/进度版本。身份和步数必须已知 |
| `ExecutionPlan` | workload、GPUConfiguration、BatchSemantics、PP/DP/TP、backend、partition/mesh SHA256、runtime options SHA256、策略、ZeRO stage、Offload target、GC、必需链路类型 | 来自输入的完整计划清单。`plan_id` 从这些语义稳定计算。卡数/并行度与 global batch/微批/GA/DP 要一致 |
| `GPUConfiguration` | role、SKU、卡数的分组，topology class、配置 ID 与版本。作用域为单作业节点形状 | 计划清单。可表达混型，准入拒绝。实际卡的 SKU、VRAM、NUMA/PCIe 归属来自 `GPUDevice`，缺失时有 UNKNOWN 分支 |
| `CPURequirement` | `reserved` 整数 millicores。可选 `worker_threads`、`cpu_work` CPU-s/step 和 `cpu_rate` work units/s。作用域为 job/rank/GPU/node，可给 NUMA | 资源证据及绑定 revision。quota 缺可信界就 UNKNOWN。逻辑 CPU 计数属于库存辅助指标，线程数和 CPU 时间不转换成预算 |
| `HostMemoryRequirement` | `peak`、可选 `resident/pinned` 均为主机 bytes。作用域为角色展开后的节点/NUMA | 容量以 peak 上界核算。驻留与 pinned 是独立证据字段，不再给已包含在 peak 中的 pinned 重复记账。显存由 `VRAMRequirement` 单独约束 |
| `BandwidthRequirement` | 每个具体 link ID 的 bytes/s，按照 host memory、PCIe、GPU Fabric、network 分域 | 来源为 link 绑定与可信带宽包络。None 表示需求未知，空 tuple 表示显式无硬带宽需求；有声明的链路仍逐一要求上界 |
| `NodePlacement` | 节点、role、rank、GPU ID、可选 NUMA、local NUMA 要求、coordinator、link IDs 与 topology revision，确定性 placement ID | 精确绑定的物理快照语义。未知 NUMA 和 offload root 按硬要求检查。快照拓扑版本变更时重新绑定 |
| `PerformancePrediction` | seconds/step 与 samples/s 分别带量纲和来源。可选 plan/placement ID | 模型版本与画像行。公开投影允许无完整身份，不作为可直接部署的候选 |
| `ResourceSnapshot` | generation、topology revision、nodes、links、不可变 leases。容量与用量按物理域 | 库存提供容量证明，计算活跃 lease 的保留量。UNKNOWN 容量不能放行要用的硬资源 |
| `AllocationLease` | lease ID、owner、plan、placement、resource revision、状态、创建/更新 generation 与非负整数 claims | 由账本分配，来源继承 requirement binding。活跃 lease 的所有权和金额必须明确 |

CPU、RAM、VRAM、带宽与 plan/placement 通过 `RequirementBinding` 共同绑定。节点 shape、GPU SKU 或具体卡/节点/链路变动时，原绑定不自动适用。[账本设计](RESOURCE_LEDGER_DESIGN.md) · [适配报告](PROFILE_ADAPTER_REPORT.md)

## CPU-only 运行

从仓库根目录执行，验收使用 Windows CPython 3.13.9 和标准库。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -v
python -B -X utf8 -m experiments.hera.h2_1.profile_replay
```

两个命令只需仓库内已提交的审计 CSV。测试账本针对明确标记的内存 fixture 验证行为，画像查询读公开测量或估计。[测试报告](TEST_REPORT.md) · [公开查询结果](../../../../experiments/hera/h2_1/profile_replay.json)
