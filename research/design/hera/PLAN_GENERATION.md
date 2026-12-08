# 有限候选生成与次序

H1 把每个候选表示为计划、GPU 形状、主机资源选项、placement 和过渡边的绑定元组。Arena 提供固定 GPU 形状与 PP 的 Cell/Proxy 思路，Rubick 提供固定资源点下枚举 DP/GA/GC/ZeRO 组合和单独 3D 缓存的例子。H1 的资源筛选和联合排序属于设计。[Arena Cell](../../audit/arena/phase_a0_2/CELL_AND_GRID_IMPLEMENTATION.md) · [Proxy](../../audit/arena/phase_a0_2/PROXY_PLAN_DEEP_AUDIT.md) · [Rubick 候选](../../audit/rubick/EXECUTION_PLAN_GENERATION.md)

| 阶段 | 输入与动作 | 输出 |
| --- | --- | --- |
| Candidate generation | 构建按 workload fingerprint、backend、软件栈、SKU、节点形状、PP 的桶。只从公开已有同域选项、可验证的运行时清单和显式校准工作单取候选。按可行图切分与逻辑 mesh 列出 DP/TP/PP，加入 GA/GC、ZeRO-DP 与 ZeRO-Offload 家族。持续运行作业总保留现方案和预算内的邻近扩缩容候选。 | 版本化的完整计划与粗画像投影两个入口。学习区域不直接进入真实准入。 |
| Resource feasibility pruning | 检查 backend 实现、layer/rank 划分、stage mesh product、ZeRO 与并行组合兼容、batch/step 语义、每卡显存。初版单作业限定同 SKU。将主机需求与 PlanID 和 GPUConfig 绑定，逐 rank 展开为逐节点/NUMA 包络，先做上界供给剪枝，后做确切 placement。 | 按 `PASS/FAIL/UNKNOWN` 留有原因，FAIL 剔除，UNKNOWN 保存为待标定证据。 |
| Performance pruning | 查询键要求 SKU、plan/binding、node/fabric 域、线程、主机容量与运行条件匹配。只有在预测误差足够收紧、证据域可比时才能断言下界收益不足。不可比估计进入独立证据列表。 | 压缩同一桶内明确劣势者，保留现计划和可兑现 SLA 的候选。 |
| Pareto frontier | 同可行范围内比较 GPU 向量、逐节点主机 footprint、路径带宽、goodput/迭代时间、迁移代价、置信区间。仅当一个方案在产品的所有适用维度稳健优于另一个且至少一维严格才删除后者。不同 placement 支持域或 SKU 先分桶。 | 保留通信拓扑、GPU SKU 与 CPU/RAM 消耗不同的权衡方案。 |
| Top-K selection | 以目标 cohort（当前作业、容量稀缺的 SKU/NUMA/节点形状）先保留 incumbent 与每个有证据桶中至少一个可行代表，再用评分和稳定 tie-breaking 裁至预算。配置 K、候选数、保留理由与被剪证明一起记录。 | 有界的 `(plan,binding,placement)` 集合，供 greedy/shadow/MILP 比较。 |

## 兼容与语义

- 对均匀 batch 语义，可用 `G=PP·DP·TP` 和 `B_global=DP·microbatch·accumulation` 检验候选，前提是积累因子等价于每次 optimizer update 的 per-replica microbatch 数。非均匀 stage graph 由编译清单给每阶段 mesh 和 microbatch 路由。切换时训练语义与收敛域必须兼容。
- GA 与 GC 是独立策略参数，分别作用于 microbatch/update 和 activation 生命周期。ZeRO-DP 要标明 stage/non-offload。ZeRO-Offload 必须声明对象、host/NVMe 位置、pinned RAM、CPU 配置以及 NUMA/PCIe 路径；未知项不能通过硬准入。Rubick 的枚举并不等同于每种组合都可运行。
- 同 SKU 集群异构可为每个 SKU 生成独立候选，单作业内同型。混合扩展接口保留 stage/rank→SKU 与 per-role memory、compute、link workload。在 H2 未建立混合 GPU 测量与 runtime 支持前，不组合各 SKU 标量来制造混合吞吐。
- GPU 数、SKU 或 stage 分配改变会改变 optimizer shard、activation/batch 容量和 host per-rank 预算。发起新查询或重新标定。只对有清晰软件/硬件域且证据完整的同键复用；Arena 原查询中的 locality/大模型缩放和 Rubick plan fallback 单独算原系统基线，HERA 严格证据路径禁用这些替代。
- 如果只拥有 Arena `optimal` 和 uniform degrees，做 GPU 画像回放使用 source key。完整 PlanID 必须由 graph partition/mesh/GA/ZeRO 等清单生成。同名模型/度数或调优缓存计数都不能充当跨栈身份。[Arena 查询审计](../../audit/arena/phase_a0_1/AP_SCHEDULER_INTERFACE.md) · [估计画像字段](../../audit/arena/phase_a0_2/AP_PROFILE_SCHEMA.json)
