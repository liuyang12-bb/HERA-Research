# H3.7 异质 CPU 敏感性与自适应资源配置

HERA 在父级 CPU 预约限制并发的三个场景中，将平均 JCT 相对于固定 normal 降低 **24.22%–32.95%**。相对于固定 lean，三个场景的平均 JCT 均增加 **11.05%–13.38%**。在八槽位的宽松对照，HERA 为全部作业选择较快的 normal，达到 **20.360 s**，与固定 normal 持平，也优于固定 lean 的 **23.900 s**。

| 场景 | 固定 normal 平均 JCT | 固定 lean 平均 JCT | HERA 平均 JCT | HERA makespan | HERA 首批 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 宽松 | 20.360 s | 23.900 s | 20.360 s | 35.902 s | 8 |
| B CPU 预约紧张 | 35.394 s | 23.900 s | 26.592 s | 48.998 s | 5 |
| C 错峰到达 | 31.340 s | 18.535 s | 21.014 s | 49.785 s | 6 |
| D 低/高敏感互补 | 35.188 s | 24.014 s | 26.667 s | 49.618 s | 5 |

固定视图中，FIFO、HERA、Arena 和 Rubick 的逐作业开始、完成时刻和 Plan ID 一致。部分 lean 运行选了不同节点。HERA 的相对收益来自两计划菜单和基于资源状态的选择。在 B/C/D，关闭 CPU 评分使 HERA 恢复 normal 的逐作业时序，父级预约硬门继续生效。低敏感作业在 B/C/D 全部选择 lean，高敏感作业多数选择 normal。保留 normal 缩短了高敏感作业的执行段，也减少了可与其他作业共享的节点容量。整批结果显示，在这里 lean 的并发收益超过了 HERA 的单作业加速收益。 [完整对照与原生基线范围](BASELINE_COMPARISON.md) · [逐作业决策与消融](ABLATION_REPORT.md)

![H3.7 四种场景的整批平均 JCT](results/mean_jct.png)

H3.5 ResNet18、H2.6 ResNet18、H2.6 MobileNetV2 的配对步时倍率分别为 **1.010、1.353、1.449**（两档中位数之比）。H2.6 两类的重复区间重叠，分类仅适用于本批画像的相对次序。源测量均为同一张 RTX 3060 Laptop GPU 的单跑。父级 CPU 预约份额、虚拟拓扑和把单跑步时用于共置都是显式仿真假设。历史公开 Arena/Rubick 性能点未作为本矩阵的输入。当前只探测到一张物理 GPU，真实双卡共置效应及可部署资源上界为 UNKNOWN。 [CPU 画像和源文件](CPU_SENSITIVITY_PROFILES.md)

39 场形成有效归档，每场 24 个作业全部完成，逐作业 JCT 与等待加执行一致，资源账本归零。另有一次 FIFO 指标归档失败，导致 A 的关闭 CPU 评分消融省略，实际推进作业的尝试数合计 40。Rubick 有一次发生在调度前的 Windows 源码加载失败，恢复固定版本后复用已有七场。种子、到达、工作量、画像和资源预算保持冻结。CPU-only 套件 **247 通过，1 项千作业测试跳过**，含 5 项新增定向测试。 [冻结设计](WORKLOAD_DESIGN.md) · [原始结果、日志和校验清单](results/) · [测试日志](results/TEST_RUN.log)

可在论文中报告三个限定结果：在已测训练配置里 CPU 降配的时延响应幅度不同，硬预约会在 GPU 尚有空槽时限制并发，现有局部资源评分可优于固定 normal 但在该组紧张场景输给固定 lean。比较使用三个预先指定的确定性种子与四个固定场景，未估计普遍胜率或真实训练集群性能。

下一项优先工作是取得这些配置在同一父域、两张独立同 SKU GPU 上的匹配单跑和共置原始时序，校验固定 lean 的并发优势能否抵消实测干扰。

## 复现

在具有 HERA CPU 依赖和四个固定上游子模块的仓库根目录运行。Windows 下 Rubick 的部分历史日志名包含冒号，可按 H3.6 使用固定提交的稀疏检出，包含 `sched`、`simulator`、`artifact/71_performance_model`。重跑使用新的输出目录。

```powershell
$env:PYTHONHASHSEED='0'
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m experiments.hera.h3_7.run --out h37-replay
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:HERA_H28_LARGE_TESTS='0'
python -B -m pytest -q tests/hera
```

中断后，向同一命令传入 `--resume` 会核对冻结配置、trace 与画像并保留已有结果。调度核心默认的有界时间设置仍可通过原入口使用。本矩阵使用确定性模式的计数预算，禁用墙钟截断。 [H3.6 CPU 合同及固定版本说明](../h3_6/H3_6_REPORT.md)
