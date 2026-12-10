# HERA H3.9 调度优势验证

在 6 个冻结共同输入上，**HERA 默认 `no-fragmentation` 对 Arena、Rubick 的 12 次配对比较获得 0 胜、10 平、2 负**。CPU 紧张组的三套策略取得相同的平均 JCT。CPU/RAM 互补组中，HERA 在 C1 对 Arena 的平均 JCT 高 7.66%，在 C2 对 Rubick 高 5.04%。两场 HERA 的 makespan 更短，代价是较长的平均首次等待。

| 输入 | 作业 | HERA 默认 | Arena 共同适配 | Rubick 共同适配 |
| --- | ---: | ---: | ---: | ---: |
| A1 CPU 紧张 | 24 | 76.24 | 76.24 | 76.24 |
| A2 CPU 紧张 | 30 | 102.87 | 102.87 | 102.87 |
| A3 CPU 紧张 | 36 | 134.21 | 134.21 | 134.21 |
| C1 CPU/RAM 互补 | 24 | 179.83 | 167.04 | 179.83 |
| C2 CPU/RAM 互补 | 30 | 301.90 | 301.90 | 287.41 |
| C3 CPU/RAM 互补 | 36 | 337.48 | 337.48 | 337.48 |

表内是完整提交集合的平均 JCT，单位为模拟秒。A 组的 Host 瓶颈确实存在，但三套策略能使用同一个计划菜单，并在共同硬门下取得相同结果。C 组的节点互补带来了可见的决策差异。C2 首轮把吃满 RAM 的单卡作业放在 CPU 宽松节点，会使该节点的三个空 GPU 槽暂时无法服务当前队列。 [逐作业机制与完整指标](CONTROLLED_COMPARISON.md)

实验开关 `queue-aware` 在 C1 将平均 JCT 降至 **149.98 s**，比 Arena 低 **10.21%**、比 Rubick 低 **16.60%**。同一开关在 A1 将平均 JCT 升至 **135.20 s**，而默认策略和两个基线均为 **76.24 s**。静态放置诊断显示，等价 GPU 组合吃掉了 A1 放置名额，令队列预测只覆盖一半的同 SKU 节点。默认策略保持 `no-fragmentation`。下一优先项是让队列感知候选先覆盖物理节点，再枚举有意义的独立 GPU 组合，并在同一预算下复测。 [消融与覆盖证据](ABLATION_REPORT.md)

- 完成 **24 场正式 CPU 回放**。其中 18 场用于共同主比较，3 场用于队列感知和去费用消融，1 场为 D1 的异构持续到达验证，2 场为独立原生运行。共同协议 22 场全部完成整批作业且账本归零。D1 完成 48/48，经过 A/C 完整性验收后启动。B 已冻结并完成理论筛选，可靠的同配置 RAM 差异证据仍缺失。
- 原生 Arena 完成 12/12，原生 Rubick 完成 4/4。各自使用原生到达、性能及执行语义。共同协议对每个工作负载固定 SKU，每个 GPU 数量只有一个计划，运行期间非抢占。这些结果支持该口径下的判断。 [系统能力](BASELINE_CAPABILITY_MATRIX.md) · [原生结果](NATIVE_SIMULATION.md)
- 运行使用固定版本的 Arena 公开步时、派生的合成 lean 步时与合成 Host/VRAM 账本合同。H2.6/H3.5 的实测仅用于核查 CPU 敏感性依据。主比较使用确定性计数预算，墙钟截断关闭。调度耗时单独计量。 [画像清单](PROFILE_MANIFEST.md) · [冻结场景](SCENARIO_DESIGN.md)
- CPU 回归 **273 通过、1 跳过**。H3.9 新增定向测试 6 项，全通过。大规模压测、参数扫描及真实 GPU 训练按阶段范围跳过。 [测试日志](results/TEST_RUN.log)

## 复现

从仓库根目录运行，使用 Windows Python 3.13 CPU 环境和下方依赖表。Arena、Sia 与 Rubick 需初始化为冻结版本。Windows 可在 `upstream/rubick` 为空时运行 `powershell -ExecutionPolicy Bypass -File environment/rubick/checkout_windows.ps1`，支持上游文件名的平台可用 `git submodule update --init upstream/rubick`。测试用 pytest，作图用 Matplotlib。命令使用新的输出目录。 [CPU 依赖版本](../../../../benchmark/requirements-win-py313.txt)

```text
git submodule update --init upstream/arena upstream/sia
python -B -m experiments.hera.h3_9.run --group preflight --output h39-results
python -B -m experiments.hera.h3_9.run --group A --output h39-results
python -B -m experiments.hera.h3_9.run --group C --output h39-results
python -B -m experiments.hera.h3_9.run --group secondary --output h39-results
python -B -m experiments.hera.h3_9.run --group D --output h39-results
python -B -m experiments.hera.h3_8.native arena --output h39-results/native/arena.json
python -B -m experiments.hera.h3_8.native rubick --output h39-results/native/rubick.json
python -B -m experiments.hera.h3_9.archive --archive h39-results
python -B -m pytest -q tests/hera
```

实际运行使用冻结提交 `5d780a8d3e54ae38825a6e5c83656edafe81519f` 的调度和输入。归档工具与图表位于交付提交。环境的计时、内存高水位及测试输出会随机器变化。 [Windows Rubick 初始化脚本](../../../../environment/rubick/checkout_windows.ps1) · [可行性](FEASIBILITY_ANALYSIS.md) · [理论参考](THEORETICAL_SCHEDULES.md) · [运行提交和上游版本](results/run_provenance.json) · [输入 SHA256](../../../../experiments/hera/h3_9/inputs/manifest.json) · [结果 SHA256](results/SHA256SUMS.txt)
