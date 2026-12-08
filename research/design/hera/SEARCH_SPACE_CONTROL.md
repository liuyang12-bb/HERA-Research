# 联合搜索范围与裁剪

GPU shape、算法参数、主机配置和具体节点 placement 的完整笛卡尔积随作业及节点规模上升。H1 以已有证据域为先做逐层扩展，每级保留结果、缺测原因和候选计数。先存在完整 PlanID 与硬约束要求，之后才为估计占用预计算影子价或做跨作业组合。

## 层次

1. **离线索引**。按 workload fingerprint、backend/版本、SKU/形状、PP 和可复用的 topology class 存 plans。附每个版本化 binding 的 resource/provenance 和可选预测；`A0.2 optimal、uniform、ground_truth、Rubick measured/config` 按 source ID 建立单独读视图。
2. **可行域窄化**。用最大连续 GPU slots、各节点 CPU/RAM/NUMA decompose、每域带宽和二者映射约束做预筛。节点角色应先满足最大的最小资源/同 fabric 限制。全局总量通过后仍需完整 gang placement，启发式截断未找到解标记 `SEARCH_LIMIT`，不能当不可行证书。
3. **双层 Pareto**。桶内先对资源模板与耗时比较。具体 placement 再看未用 GPU+host slots 是否共置、路径容量和迁移代价。同域 A 仅在 `cost_upper(A) ≤ cost_lower(B)` 且至少一项严格、所有硬约束与 optional 权衡域可比较时支配 B；对确定性容量可使用确证上界，资源维度换算各自保持单位。UNKNOWN、噪声区间交叠、多种 SLA conversion 不相互支配。
4. **受控 Top-K 与事件局部更新**。预算优先 incumbent、可满足 SLA 的最高下界、每 SKU/拓扑的较低 host demand，以及不同放置 footprint 的候选；各桶配额达到总 K 时保留覆盖报告。节点或链路变化只重评受影响的 binding/placement 缓存，checkpoint 失败后以实测失败状态失效对应过渡边。
5. **安全比较**。缓存键至少含 topology snapshot、capability manifest、resource/calibration version 和 assign generation。打分里缺值不可当 0，可信区间用于排序而非认证。在固定样例上检验启发式 Top-K 与小规模受限 MILP 的收益差和假阴性。

令原型计划数为 M，资源域为 D，每计划尝试 B 个匹配布局，N 为节点数，L 为候选涉及的路径/共享域数。枚举+检查成本约为 `M·B·cost_match(N,L,D)`。候选集的朴素稳健前沿可为 `O((MB)^2 D)`，以 Top-K 增量实现可降至约 `O(MB K D)`，但不保证保存完整前沿。上线后每次事件要记录时间预算、实际 B/K、被剪种类、UNKNOWN 比例、容量通过率和 MILP gap。上述是设计复杂度，未进行集群扩展性实测。[Arena Pareto 实现](../../audit/arena/phase_a0_2/PARETO_PRUNING_AUDIT.md) · [Rubick 敏感性](../../audit/rubick/RESOURCE_SENSITIVITY.md)

## 已有先例边界

Proxy、Pareto、预登记布局、3D 增量搜索本身已有先例。潜在差异来自主机容量和拓扑资源在候选进入前沿、比较 GPU 形状、绑定与过渡准入时使用同一可验证域。用相同候选集对 GPU-only、全联合、可关闭约束的版本做对照，测量的是机制影响。[新颖性审查](RESEARCH_NOVELTY_REVIEW.md)
