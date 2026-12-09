# HERA H2.8 代码阶段

工作分支为 `codex/hera-h2-8-scalable-search`。从 H2.7 `ba41bbbf022780471442987bc6e4039c23c0a519` 开始。源码改造、优化前小型剖析、单元测试及 12 作业小验证已归档。大规模基准、预算扫描和精确的大规模性能结论等待确认后执行。本轮没有提交 1,000 作业、2,000 GPU 或 5,000 作业的测量数字。

本地复核只需 CPU。全量单元测试默认跳过显式 1,000 作业压力测试。以下第三条只预览矩阵。

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -q
python -B -X utf8 -m experiments.hera.h2_8.manifest --verify
python -B -X utf8 -m experiments.hera.h2_8.sweep
```

[基线剖析](BASELINE_PROFILE.md) · [架构](SEARCH_ARCHITECTURE.md) · [小规模结果](SEARCH_QUALITY.md) · [规模基准准备](SCALABILITY_BENCHMARK.md)
