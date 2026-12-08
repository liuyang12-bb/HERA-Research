# 画像覆盖与缺口

固定工件的只读交叉对比确认，已发布 optimal 完全等于对 optimal/prof_database_opt.pkl 做键规范化后的内容。这里的 329 是模型/批量×设备配置的标量数。estimate_all 有重复候选记录、空列表和独立 −1 哨兵，不能用记录数替代唯一可行策略数。见 [结构化对比](profile_evidence.json)。[键与字段映射 · database/gen_prof_database.py:49–114](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L49-L114) · [成功与失败条目 · runtime/jaxpr/crius_uniform_profile.py:157–171](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_uniform_profile.py#L157-L171)

| 覆盖维度 | 调度主路径 | 独立 artifact 与限制 |
| --- | --- | --- |
| GPU 型号 | optimal 为 A100、V100、A40、A10 | estimate tuple 行覆盖 A100、A40、A10。在已审计 estimate aggregate 没有 V100 tuple 行，不推断所有 raw 工件均无 V100。 |
| GPU 数量 | 1/2/4/8/16，形状由 host 数、每 host 卡数编码 | estimate 五元组 2,228 条，分布为 32/356/949/480/411 行，覆盖 549 个设备键的 373 个有 tuple 的键、168 个空列表和 8 个仅哨兵键（120 条 −1）。 |
| 模型/batch | 3 家族、16 个模型规模、46 个组合键，batch 128/256/512/1024 | estimate 54 组合键。发布与估计同模型/设备交集 243 键，182 键有估计 tuple，数据并非一套可互换的矩阵。 |
| PP/DP/TP(MP) | optimal 中无分解；only_dp 的回退构造 DP tuple | estimate 包括 35 种 PP/DP/MP 三元组，执行级 layer partition、stage shape 在 tuning 数据，不从 329 个标量恢复。 |
| GPU 显存 | 静态 max_mem 和独立 DP 门控，optimal 本身无显存字段 | HLO profiler 有 GPU 足迹；revision 模式代码读取六字段的末尾显存指标，当前 pkl 未使用该 schema。 |
| CPU/Host RAM/NUMA | 画像键和值均无这些数据 | Runtime Ray 的固定 CPU 设置与 HLO GPU 显存模型不提供作业 CPU/RAM 画像。 |
| PCIe / 网络 | 画像 lookup 没有 per-link 参数或节点图 | 独立通信工件估同/跨节点时间，可区分 IB 选项。显式 PCIe 带宽字段在已检查调度画像中缺失。通信成本是离线模型输入，无法作为当前调度器可预留网络带宽。 |

数据和源码交叉定位。 [A0.0 公开画像统计](../profile_inventory.json) · [形状键 · db_querier.py:102–140](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L102-L140) · [显存和 DP fallback · db_querier.py:157–286](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L157-L286) · [编译期 GPU 足迹 · runtime/jaxpr/runtime_profiler.py:1210–1246](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1210-L1246) · [Runtime CPU 与网络参数 · runtime/crius_worker/worker_runtime.py:354–380](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L354-L380) · [离线通信估计 · runtime/cell/cell.py:989–1050](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/cell/cell.py#L989-L1050)

交付风险。形状或设备类型不覆盖时，默认 lookup 只在同 GPU 类型和同 batch 做受限回退。没有可比键会失败。同一个类别的 GPU 容量、HBM 带宽、主机 RAM 与链路带宽应保持独立。缺失计划资源需求如何影响调度属于未来待验证问题，不能从未测试的配置补出数值。[查找边界 · db_querier.py:113–140](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L113-L140) · [标量失败与输出 · db_querier.py:212–245](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L212-L245)
