# H2.10 等价 GPU 探针

## 最小复现

使用 H2.9.2 的 roomy 库存、原计划目录，前三个双卡作业分别占据 n0、n1、n2。在 n3 比较第四个作业的三个可行候选：

| 机会成本 | ram-fast | ram-lean | ram-wide |
| --- | ---: | ---: | ---: |
| H2.9.2 代表卡探针 | 1.0 | 1.0 | 1.0 |
| H2.10 正式计数探针 | 0.0 | 0.0 | 1.0 |
| 完整 GPU 放置参照 | 0.0 | 0.0 | 1.0 |

实际提交 n3/g0 的 `ram-fast` 后，`cpu-lean` 与 `ram-lean` 各自用 n3/g1 做硬准入都得到 `PASS`。旧探针把单卡需求的所有 GPU 分配绑定到代表卡 g0，因此失去了这个可行证据。旧基线在改代码前运行并归档。正式计数和完整枚举在这条 roomy 回放上的逐作业计划、放置、开始和结束均一致。[修复前复现](results/before_fix_probe_reproduction.json) · [正式实现与完整枚举](results/probe_reference.json)

## 正式维护方式

物理设备上的等价键包括 SKU、经证实的 VRAM 容量、NUMA 标识和 PCIe 链路标识。计数池按节点分开。缺少 SKU 或可信 VRAM 的设备保持具体 GPU ID。只有从无显式物理放置限制的模板产生、且在空库存上通过完整硬准入的探针方案，才把具体 GPU_SLOT 与其 VRAM 证据转换成同类卡的数量需求。每块替代卡具有已核验的相同 VRAM 容量，且 GPU_SLOT 为独占。CPU、Host RAM、NUMA 域与链路的 claims 仍按原域检查。显式 `allowed_placements` 和普通具体 GPU 探针使用实际 GPU ID。实际提交仍调用现有账本，在具体设备上重新检查 GPU、VRAM 与所有主机／链路约束。[设备等价键](../../../../hera/resources/gpu_equivalence.py) · [计数探针](../../../../hera/scheduler/incremental_fragmentation.py) · [硬准入](../../../../hera/resources/feasibility.py)

初始化遍历设备一次，按照 GPU_SLOT 的变化增量更新各类空闲数。索引把每个具体资源键或 GPU 类别映射到受影响的探针签名。试探一条候选时，从该候选的 claims 推导局部差量，并在原有探针检查额度内更新涉及的签名。签名和差量聚合均受现有放置和评估上限约束。状态同步消耗相同的探针评估额度。若更新本身超出额度，返回 `DEMAND_SYNC_LIMIT`。缓存包含账本 generation、拓扑、探针池版本和具体候选。提交或释放后的旧 generation 条目无法复用。

节点 Top-M、放置 Top-K、分支或搜索截断均记录为覆盖缺口。多节点布局只枚举有限线路，额外标记 `NETWORK_ROUTE_COVERAGE`。存在一个已验证方案时，探针维持 PASS。覆盖不完整时，已枚举方案均失效只能得出 UNKNOWN。已知可行需求受试探影响后转为 UNKNOWN 时，边际费用本身也返回不确定，并沿用搜索的保守评分下界。小夹具上的完整枚举仅用于参照，主回放的 `exact_gpu_sets` 保持 `false`。

回归测试覆盖一张／两张占用、等价 ID 置换、不同 VRAM／NUMA／PCIe／SKU、显式绑定、提交与释放后的缓存状态、以及未覆盖节点保留 UNKNOWN。[回归测试](../../../../tests/hera/test_h2_10_probe_equivalence.py)
