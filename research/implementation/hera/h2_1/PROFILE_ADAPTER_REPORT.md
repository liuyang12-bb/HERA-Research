# 两个公开画像 Adapter

Adapter 只读固定审计 CSV 并验证 SHA256。每条 `CandidateProfile` 保留来源、固定上游 revision、审计 CSV 行、原始查询字段、设备/布局和可用度数、批次语义及原生记录状态。时间和吞吐有单独证据与量纲。只匹配调用者显式传入的键，省略的字段返回原有多行，找不到精确键返回空结果。

| 数据源 | 实读 | 可直接使用的值 |
| --- | --- | --- |
| Arena A0.2 覆盖表 | 5,092 行，2,054 ESTIMATED、327 EXACT、2,406 UNKNOWN、305 FAILED。336 条有限时间行带重复键冲突标记 | 有限正值的 SKU、GPU 数、节点形状、PP/DP/MP、时间及源表吞吐。9 条 ground-truth 的记录匹配状态保留 EXACT，其时间证据用 MEASURED |
| Rubick R0 覆盖表 | 576 条画像，572 MEASURED、4 FAILED。另有 1,228 行 workload 请求留在原审计表 | 实测档位的 raw plan、placement、卡数和 time。校准列 ms 转秒并保留来源区分。源表提供线程数时按其档位报告，CPU quota、RAM、链路预算和未记录的 GPU SKU 保留 UNKNOWN |

[原 Arena 表](../../../audit/arena/phase_a0_2/AP_PROFILE_COVERAGE.csv) · [原 Rubick 表](../../../audit/rubick/PROFILE_COVERAGE.csv)

## 精确查询示例

```python
from hera.profiles import ArenaProfileAdapter, RubickProfileAdapter

arena = ArenaProfileAdapter(".")
rubick = RubickProfileAdapter(".")
arena_rows = arena.query("wide_resnet_1B_512", gpu_sku="a40",
                         placement="2_a40_2_n_2_d", parallelism=(2, 2, 1))
rubick_rows = rubick.query("llama7b_bsz16", placement="1",
                           raw_plan="zero-offload+gc", cpu_threads_per_gpu=4)
```

Arena 的同布局和三元组在 A10、A40、A100 读到约 28.376、22.559、17.009 秒的估计。Rubick 的同布局 Offload+GC 公开线程档位 2/4 分别为 66/46 秒，线程档位不代表独占 CPU 核数。在两个已有独立数据表中，同名模型、度数或策略没有跨系统 join。

两个 Adapter 都缺完整执行语义和可核验节点主机资源包络，结果的 `plan_id=None`。Rubick 校准 batch 字段保留为 `PROFILE_INPUT_BATCH`，无法核实全局 optimizer step 样本数的行，其 samples/s 为 UNKNOWN。失败哨兵、非有限时间及原表空白不被拿来算吞吐。相同源键的冲突记录全部保留。精确查询没有跨 SKU fallback 或插值。[运行结果](../../../../experiments/hera/h2_1/profile_replay.json)
