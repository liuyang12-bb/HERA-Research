# 运行 HERA 独立模拟器

在仓库根目录使用 Python 3.11 或更新版本。独立运行不要求 GPU、上游子模块或第三方 Python 库。

```powershell
$env:PYTHONHASHSEED='0'
python -B -m hera_sim.run --workload experiments/hera/h3_8/examples/workload.json --cluster experiments/hera/h3_8/examples/cluster.json --config experiments/hera/h3_8/examples/config.json --output h38-example
```

输出 `simulation.json` 含输入语义、作业、调度轮次、预约积分、完成状态、耗时和峰值内存。示例同时提供两种 GPU SKU，一个作业有单卡和跨节点双卡候选，使用已明确标成 `SYNTHETIC_PROFILE` 的独立形态性能点。另有 `queue_bounded.json` 用于真实墙钟预算下的联合模式。 [示例目录](../../../../experiments/hera/h3_8/examples)

## 文件约定

- 两个输入文件的 `schema_version` 为 1，`resource_class` 为 `SYNTHETIC_FIXTURE` 或 `EXPLICIT_SIMULATION_RESERVATION`。
- 集群文件列出节点 `id`、`cpu_m`、`ram_bytes`、`gpus`、`numa` 和可选父域。每张 GPU 需要全局唯一 ID，可绑定一个 NUMA 与 PCIe 域。空 NUMA 列表表示已声明无细分池。链路记录节点列表和 bytes/s。
- Workload 文件的 `workload_types` 定义模型、输入标识、全局 batch、精度、优化器、语义和计划。计划填写每节点角色的 SKU、GPU 数和 rank 资源、DP/TP/PP、microbatch、累积步数及步时。用于测量或公开画像的 timing 必须绑定源计划、SKU、GPU 数量与全局 batch。模拟计划声明 `SYNTHETIC_PROFILE`，缺失步时用 `UNKNOWN` 和 null。
- `jobs` 记录唯一 ID、类型、到达秒、正整数 optimizer steps 和可选 priority。预算合同包含可选每作业父级预约字段 `parent_cpu_budget_basis_points`。各 CPU 单位不互换。
- 省略配置文件时，默认 `no-fragmentation`、每作业 5 ms、每轮 100 ms。可选 `completion-no-fragmentation` 和 `queue-aware`。主确定性实验使用 `deterministic_replay`，关闭墙钟切断但保留计数限额。 `diagnostics` 支持 `off`、`sampled` 和 `full`，sampled 记录固定上限的事件样本。完整样本适合小追踪审计。

## 共同协议与原生复现

两套上游原生和共同适配实验需要固定子模块及仓库已有 CPU 依赖。Windows 上 Rubick 带冒号的历史日志可通过固定 SHA 的稀疏检出排除，需要 `sched`、`simulator`、`artifact/71_performance_model`。原生入口应各在自己的进程运行。

```powershell
python -B -m experiments.hera.h3_8.run --scene tight24 --output h38-results/controlled/tight24
python -B -m experiments.hera.h3_8.run --scene staggered48 --output h38-results/controlled/staggered48
python -B -m experiments.hera.h3_8.native arena --output h38-results/native/arena.json
python -B -m experiments.hera.h3_8.native rubick --output h38-results/native/rubick.json
python -B -m experiments.hera.h3_8.figures --archive h38-results
python -B -m experiments.hera.h3_8.archive --archive h38-results
$env:HERA_H28_LARGE_TESTS='0'
python -B -m pytest -q tests/hera
python -B -m experiments.hera.h3_8.historical
```

复现画像输入可在读取过固定的 H3.7 归档后执行 `python -B -m experiments.hera.h3_8.freeze --out h38-frozen-check`，生成文件应与仓库冻结输入字节一致，共同执行使用仓库内冻结文件。 [原始结果和日志](results/)
