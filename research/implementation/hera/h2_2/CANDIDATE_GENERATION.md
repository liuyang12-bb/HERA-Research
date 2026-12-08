# 候选生成与证据绑定

## 可准入候选

输入为 `Job`、有限 `PlanOption` 目录、`ResourceSnapshot` 和 `EvidenceCatalog`。每个 `PlanOption` 带一个完整 H2.1 `ExecutionPlan` 及放置意图。Plan 固定工作负载指纹、GPU SKU 与角色 GPU 数、PP/DP/TP、batch/梯度累积语义、分区和 Runtime 选项指纹、ZeRO、Offload 与 activation checkpointing 设置。匹配工作负载后，统一同一作业的全局 batch 以比较每步时间。只接受单 SKU Plan，集群可同时供应多种 SKU。

具体 `AllocationCandidate` 包含 Job、完整 Plan、`NodePlacement` 及 `ResourceRequirements`。`GeneratedCandidate` 另外携带绑定的 `PerformancePrediction`、完整来源列表和稳定 Candidate ID。物理放置固定节点角色、GPU ID、rank、NUMA、共享链路和拓扑版本。资源条目保留原生单位与作用域，CPU 配额用 millicores，Host RAM 和 GPU VRAM 分别用 bytes，带宽用 bytes/s。

## 枚举与去重

1. 为每个匹配 Plan 搜索有界物理放置。
2. 仅使用键 `(Plan 来源系统, Plan ID, Placement ID)` 的证据。候选间改变 GPU 数、SKU、执行选项、物理 GPU 或拓扑版本都会要求对应证据。
3. 等价重复项合并来源；同一键存在冲突时保留诊断并置为 `UNKNOWN`。没有证据时，CPU、RAM、VRAM、缺失性能以及未核验的要求均保留缺失。
4. Candidate ID 由版本、owner、来源系统、Plan ID、Placement ID 和资源/性能语义生成。来源位置等元数据不影响等价候选 ID。
5. 先按来源系统与 Plan ID 分桶，各桶按放置键和候选 ID 排序。轮流取每桶的首个未选候选直到 Top-K。此步骤不看策略或事后成绩，保留 Plan 多样性。记录搜索分支数、截断状态和截断前候选数。合成回放用 Top-K 24、每 Plan 24 个放置和每 Plan 128 个搜索分支。

上游时延观测和要求证书分别绑定。只有 H2.1 接受的已认证容量下界与需求上界可参与硬准入。本阶段没有画像外推器、自动跨 SKU 复用、或同名 Plan 合并。

## 公共画像投影

`CandidateGenerator.project` 接收 Arena 和 Rubick 的 H2.1 Adapter 原始输出，按来源命名空间分别构建稳定存档候选，保留查询键、原始单位和性能状态。Arena 保留原生 PP/DP/MP，Rubick 保留原生计划字符串和配置的线程/GPU。Arena 的 MP 字段保留原义；有完整证据的 HERA Plan 才使用经核验的 TP/分区定义。Rubick 有计划和 CPU 配置档位的记录仍缺可核验的 quota、Host RAM 和 SKU 等字段。两类投影是独立类型，部署前需要外部提供完整 Plan、物理放置和证书。详见 [实验](EXPERIMENT_REPORT.md)。
