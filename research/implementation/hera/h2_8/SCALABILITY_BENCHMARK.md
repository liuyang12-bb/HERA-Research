# 规模化基准入口

设计固定 A 125×8 GPU / 1,000 作业，B 250×8 / 2,000 作业，C 500×8 / 5,000 作业。三种合成 GPU SKU，四类 CPU/RAM 预算，两个固定种子。统一归类为 `SYNTHETIC_FIXTURE`。A 版本通过 H2.7 原排序与事件回放入口，接入相同的单节点合成配置。B 用候选和硬检查缓存加旧精确碎片；C 替换增量碎片后仍线性筛节点；D 加索引；E 再启用兼容 Pareto 与设备等价绑定。

截至本轮交付，A/B/C 三种大集群规模均未启动。比较工具能单独运行一个规模、预算、种子和版本，或预览全部组合。原始 H2.7 大规模运行可设置 wall-clock 上限。到限结果保留为未完成，JCT 不填估计。大规模报告的延迟、命中率和调度质量等待正式数据。

```powershell
python -B -X utf8 -m experiments.hera.h2_8.sweep
```

该命令只列出矩阵。实际启动需要显式提供 `--execute-large`；预算扫描可把参数覆写 JSON 传给 `benchmark --overrides`。大规模测项与结果字段由实验入口和配置定义。

[矩阵配置](../../../../experiments/hera/h2_8/benchmark_design.json) · [搜索参数](../../../../experiments/hera/h2_8/search_config.json)
