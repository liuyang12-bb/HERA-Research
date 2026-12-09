# H3.6 父级预约合同与基线视图

| 维度 | 语义与实现 |
| --- | --- |
| Windows 硬上限 | H3.5 子级请求与回读为父级的 100% 或 50%。父级请求与回读为 4000 原生 basis points，作用范围包含后代进程。本轮沿用 H3.5 原始证据和部署上界 UNKNOWN。 |
| 实际 CPU | 稳态进程树 CPU 秒、CPU 秒/墙钟秒和 H3.5 单卡经验预约各自保存。亲和性与原生父域另存。 |
| 模拟父域 | 每虚拟节点一个唯一 `ParentCPUBudget`。`parent_cpu_budget_basis_points` 使用整数，合同容量与需求份额单独存储，以实际 placement 的 coordinator 父域为准。 |
| 硬门与账本 | 启用节点逐作业检查必须存在的父域需求，域或单位错误明确拒绝，缺失或无可信界返回 UNKNOWN。候选限单节点单 GPU，租约只记一次父域 claim。父域与其他资源共用原子预留、提交、回滚、释放和快照。 |
| 候选与索引 | 计划 fingerprint 和 Pareto 资源向量包含预约证据。残余容量索引通过账本变更刷新。候选绑定缓存跟踪拓扑及模板，硬门缓存跟踪状态及代数。未知仍可被检查，不能变成可提交候选。 |
| 评分 | 用父域预约在现有 CPU 项中的份额替代物理 CPU 项。RAM 规则照旧。关掉 CPU 评分只改 `cpu_cost`，会保留菜单、CPU/RAM/VRAM 硬门、资源账本、队列和 count 限额。 |

合同以四个虚拟父域归档。原始物理 UUID 只出现在源证据与环境记录中。模拟结果的虚拟设备使用原 SKU 的新设备 ID。物理 CPU、Host RAM、VRAM 的模拟合同与父域池独立，无原生 CPU threads 或 millicores 换算。严格部署准入没有构造任何新认证。 [生效配置](results/effective_config.json) · [历史原始画像](../h3_5/results/profiles.json)

## 原生核心及外部职责

- **Arena-normal-view / Arena-lean-view** 各绑定一个独立单计划查询视图。两个配置的原生查询 key 相同，分别调用原生 `Scheduler._fit_one_job` 及其计划可行性和增益路径。适配器把原 SKU 和节点虚拟槽位数提供给原生节点表，显存容量注明为 GiB，微结构与带宽字段留空。超出当前单卡 scope 的查询返回不可用。沿用已有的外部同计划、跨节点、有界回退及共同准入。运行中变更继续排除。
- **Rubick-normal-view / Rubick-lean-view** 各给普通 `resnet18_cifar` 路径一个 Plan ID 及其步时。原生 `MorphlingPolicy.optimize` 继续产生提案。索引 2–8 是其斜率查询的同值平台，只指回支持的 g=1 行，0 和 -1 保留原适配器哨兵。提交前拒绝非单卡或不匹配的执行提案。外部可行回退只用同一个允许的 Plan ID。原生 CPU/RAM 帐目仅用场景里独立声明的物理模拟需求，仍按 500m 和 1 GiB 为一个 Rubick 投影单位。反馈只使用共享账本已接受的租约。
- 基线视图分开给 normal 与 lean，避免同卡数计划在原生选择键中互相覆盖。它们说明各固定配置下的排程能力。HERA 可用两个 Plan ID 比较，基线未新增同卡数 CPU 档的原生枚举。四个视图均执行同一固定工作量，共同准入与执行器负责真实落账和模拟完成事件。

主矩阵统一为 `deterministic_replay`，关掉 HERA 与外部回退的墙钟截断，保留 H2.8 原有搜索计数和回退的每作业 6 候选、每轮 24 检查。默认 bounded 仍使用 HERA 的每作业 5 ms、每轮 100 ms 以及回退 8 ms。这些是协作式工作预算。主矩阵未另跑 bounded 性能场，通过注入时钟的定向测试验证它在预算耗尽时保留已验证可行候选。

真实共置采集独立于模拟租约，沿用 H3.5 子进程保护、父域内存保护和 barrier。只有物理设备与现有训练环境满足前置条件时才运行。当前未采集到的新共置字段和 `alpha_pair` 为 UNKNOWN。 [采集与覆盖状态](results/pair_status.json)
