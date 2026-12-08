# AP 覆盖缺口与 Simulator 接口

| 层级 | 可复核计数 |
| --- | --- |
| 54 个模型/batch × 20 个原始设备键 | 1,080 个画像槽。549 个键存在，531 个键缺失 |
| 存在的 549 个键 | 358 个有有限正值时间，168 个空列表，23 个只有失败记录 |
| 在已存在设备键内枚举 `PP×DP×MP=GPU_count` 的二次幂三元组 | 1,705 个三元组缺记录身份。1,444 个位于空列表，141 个在非空设备键未记录，120 个无法归因于裸 sentinel |

`AP_PROFILE_COVERAGE.csv` 同时保留设备缺失行和策略缺失行。机器计数中 `device_key_empty` 共 1,612 行，包含 168 个空设备键的标记和 1,444 个预期三元组。其余缺失是 531 个缺失设备键、141 个已存在非空设备键中的策略未记录、120 个裸失败缺少策略归因。总 `MISSING` 为 2,404 行，其中 1,705 行有明确待查三元组。分母只在已出现设备键中审计，不估计未来部署的覆盖率。`FAILED` 的裸 `-1` 与无法归因的 `MISSING` 查询视图指向同一证据缺口，汇总时不可把二者当作独立失败。

| 问题 | 证据结论 |
| --- | --- |
| Simulator 能直接消费估计库吗 | 不行。真实 CPU 探针返回 `KeyError: 'optimal'`。`search_max` 默认选择 `all` 或 `optimal`，原估计数据顶层从模型键开始。生成器的 `_process_estimate()` 用 tuple 键、遇整数会下标失败，并在首个设备块提前 `exit(0)`。查询消费方需要字符串键，`only_dp` 还假定 DP 键存在。 |
| 需要哪些转换 | 外部读取、核对精确键、过滤失败、处理重复、声明资源身份、规范化字符串键。CPU 探针以 6 行实际数据在进程内验证 `all` 字符串键路径，保持原库文件原样。 |
| 同一并行度是否能跨 GPU | 可以在记录覆盖重合时逐键查对。设备类型、总卡数、节点数和每节点卡数明确。重复键的历史差异、设备前缀冲突及异构卡混放仍是缺口。 |
| 是完整执行计划吞吐吗 | `batch / e2e_s` 可为该名义三元组与精确设备键给出 samples/s。缺少 pipeline layer IDs、每阶段形状、微批数、调度/重算/优化器分片细节、fabric 和缓存版本，无法稳定绑定到任一调优库计划。 |
| 策略和主机资源覆盖 | 有 DP、PP 和 MP/张量分片组合，均匀遍历。独立 ZeRO stage 与 Offload 位置、CPU/NUMA/RAM 容量或带宽均无列。代码中的 `--load_with_cpu` 和 `prefer_reduce_scatter` 不能构成 Offload 画像。 |

源匹配策略与研究脚本有独立用途。原 `__gen_l1_l2_keys()` 会尝试更紧凑的同型布局、同家族更大规模，并应用吞吐缩放。`__valid_iter_time` 还有调度周期上限。研究脚本进行精确键读取，保留有效长迭代并将资源不可用留给调用方。[db_querier.py:102](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L102-L155) [db_querier.py:247](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L247-L351) [gen_prof_database.py:98](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L98-L143)

任何版本的同名模型或相同 PP/DP/MP 都无法自动复用主机需求。将 `dp_mem.json` 中的显存标量当作主机 RAM、将 `ray start --num-cpus` 当作并行计划实测需求，都会错误放行或拒绝计划。[db_querier.py:157](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L157-L181) [worker_runtime.py:350](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/worker_runtime.py#L350-L376)
