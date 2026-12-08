# Arena AP 画像清点

基线为 Arena `87b09e9109158e351803a940ef089b75d581485a`。结果来自固定文件的受限反序列化和逐条校验。[输入哈希](AP_INPUT_HASHES.json) · [完整矩阵](AP_PROFILE_COVERAGE.csv) · [精确计数](AP_PROFILE_COUNTS.json) · [字段定义](AP_PROFILE_SCHEMA.json)

| 来源 | 模型 × 全局 batch 键 | 设备键 | 有限正值记录 | 失败/空 |
| --- | ---: | ---: | ---: | --- |
| `estimate_all/prof_database_est.pkl` | 54 | 549 | 2,054 | 120 个 `-1`，174 个带并行度的 `+inf`；168 个空列表 |
| `database/prof_database.pkl` 的 `optimal` | 46 | 329 | 318 | 11 个 `-1.0` |
| `ground_truth/*.pkl` | 3 | 4 | 9 | 2 个空列表 |
| `tuning_database.pkl` | 20 个 Cell 计划集键 | 全为 A40 | 156 条计划字符串 | 2 个空计划集；单独只有 1 个选中 PP 键 |
| `dp_mem.json` | 36 | 每键 5 个 GPU 数档位 | 90 个正值 | 90 个 `-1`；量纲为 GPU 显存需求 |

## 模型与规模

| 家族 | `estimate_all` 中出现的规模 | 有至少一条有限正值的规模 | batch |
| --- | --- | --- | --- |
| BERT | 760M、1.3B、2.6B、6.7B、15B、39B | 760M、1.3B | 128、256、512 |
| MoE | 690M、1.3B、2.4B、10B、27B、70B | 690M、1.3B、2.4B | 256、512、1024 |
| Wide ResNet | 500M、1B、2B、4B、6.8B、13B | 500M、1B、2B、4B | 256、512、1024 |

`estimate_all` 有 20 个不同的原始设备键，共 19 个 `(GPU 型号, 节点数, 每节点 GPU 数)` 组合。用设备键后两段计算 GPU 数，并保留前缀。`1_a100_2_n_2_d` 与 `2_a100_2_n_2_d` 共享规范化资源形状，调度查询器生成后者。保留两者的独立证据身份。

| 维度 | 有限正值记录分布 |
| --- | --- |
| GPU 型号 | A10 808，A40 813，A100 433 |
| GPU 总数 | 1 卡 25，2 卡 316，4 卡 863，8 卡 453，16 卡 397 |
| 节点数 | 1 节点 310，2 节点 658，4 节点 689，8 节点 397 |
| 每节点 GPU 数 | 1 卡 462，2 卡 1,422，4 卡 170 |
| PP、DP、MP | 各自取值为 1、2、4、8、16，共观察到 35 个三元组。逐策略计数见机器结果 |
| Batch | 128 为 106，256 为 686，512 为 690，1024 为 572 |

## 原料与产物对账

- `estimate_all/raw_data/` 的 99 个文件来自 `a10_a40/`（54）和 `a100/`（45）。按 `merge()` 合并，与聚合库逐模型、逐设备、逐位置相等，比较时将 NaN 视作同一数值类别。外层另有 45 个独立模型文件，共 144 个设备键，133 个同值，11 个同键不同内容。它们没有再次并入查询库。`optimal/raw_data/` 的 119 个文件同法复核，329 个键值吻合，键规范化后与发布版 `optimal` 相等。[parse_raw_data.py:23](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/prof_log/parse_raw_data.py#L23-L53) [gen_prof_database.py:49](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L49-L95)
- `estimate_all` 的证据类型为 **GPU 算子测量加通信/流水线估计**。均匀遍历器固定 `PP×DP×MP`，调用 `profile_once(..., estimate_e2e=True)`，按槽位写入四项秒数或裸 `-1`。发布记录的四项秒数与源码的估算明细语义一致，但固定版本 `profile_once` 的非 Cell 返回分支目前将前三项返回 `-1`。原聚合数据的精确采集版本、命令和逐条选项为 **UNKNOWN**。[crius_uniform_profile.py:113](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_uniform_profile.py#L113-L171) [runtime_profiler.py:1998](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1998-L2015) [runtime_profiler.py:2280](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2280-L2311)
- `ground_truth` 中的非空行形如 `((PP,DP,MP), seconds)`，对应指定并行度的 Alpa 端到端测量写入分支。`optimal` 为 Alpa 优化测量标量格式及人工/失败记录，发布库无法从标量恢复计划或复验每行的采集配置。两种计时都作为发布证据读取。[runtime_profiler.py:1723](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1723-L1758) [runtime_profiler.py:2434](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2434-L2459)
- `inspect_dp/wide_resnet_500M_256.pkl` 的 SHA256 和 pickle 指令已登记，指令含对象构造操作，本次没有反序列化对象。仿真实际读取 `dp_mem.json`，其 180 个标量按 GPU 数索引用于 DP 显存门槛。[db_querier.py:80](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L80-L85) [db_querier.py:157](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L157-L181)

CPU 稳定查询只接受有限且大于零的 end-to-end 秒值。A0.1 的 2,228 是带并行度的元组数，本阶段进一步把其中 174 条 `+inf` 判为失败。其通信分项同时存在 NaN。有限正值的 2,054 条分项全为有限非负数，零通信允许。
