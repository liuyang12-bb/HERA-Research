# Phase A0.0 验收报告

Arena 已从官方 GitHub 重新克隆，Windows CPU-only 环境已建立，FCFS、Sia、Gavel 和 Arena/Crius 均在最终 smoke 中完成 2/2 条作业。上游唯一 gitlink 的 URL 映射缺失，子模块完整性单独标记为未通过。原版仿真使用提交内跟踪的 Philly trace 和画像。

| 验收项 | 结果 |
| --- | --- |
| 官方版本 | `ae-eurosys`，`87b09e9109158e351803a940ef089b75d581485a`，Apache 2.0 |
| 平台 | Windows x64，CPU-only |
| Python 环境 | `hera-arena-sim`，Micromamba 2.10.0，Python 3.13.9，Pandas 2.3.3。GLPK_MI 与 CPLEX 均通过 MIP 实测 |
| 官方画像 | 9,417 字节，`optimal` 分区，329 条迭代记录，4 种 GPU，3 个模型家族，16 种模型规模 |
| 最终输入 | Philly 原始 CSV 第 32 和 50 行（含表头），2 条作业，3 个节点共 6 张模拟 GPU，1000 轮 × 300 模拟秒 |
| 兼容补丁 | 无需上游源码补丁。Pandas 版本固定，研究脚本使用显式的画像路径与基线可行性筛选 |
| GPU 功能范围 | 真实 GPU Runtime、JAX GPU 训练、CUPTI 内核画像和 NCCL 通信画像未验收 |

## 最终 CPU 仿真

| 策略 | 完成作业 | JCT 明细（模拟秒） | 平均 JCT（模拟秒） | 平均 / 峰值吞吐（samples/s） | 实际耗时（秒） |
| --- | ---: | --- | ---: | ---: | ---: |
| FCFS | 2/2 | 193500、183000 | 188250 | 25.517 / 41.322 | 14.052 |
| Sia | 2/2 | 65400、136800 | 101100 | 25.499 / 70.824 | 14.205 |
| Gavel | 2/2 | 193500、183000 | 188250 | 25.517 / 41.322 | 14.126 |
| Arena/Crius | 2/2 | 107400、84600 | 96000 | 23.640 / 72.438 | 14.153 |

Sia 的 GLPK_MI 和 Gavel 的 CPLEX 在最终运行中均报告 optimal。平均吞吐采用同一观测窗口，含空闲轮。该小样本验证 CPU 仿真的完整路径。

本地验收在 `experiments/smoke/a0_0_final/` 记录各策略的命令、日志与原版数组。按运行指南可生成同类记录。历史运行记录含研究脚本的相对路径故障、240 轮无完成作业、初始三作业的 Gavel 放置失败，以及修正筛选后的三作业截尾结果。

## 交付与后续审计入口

- 下载与兼容性记录见 `DOWNLOAD_MANIFEST.md`、`HOST_ENVIRONMENT.md` 和 `DEPENDENCY_AUDIT.md`。
- 画像结构与机器可读统计见 `PROFILE_DATABASE_OVERVIEW.md` 和 `profile_inventory.json`。
- 基础入口见 `INITIAL_SOURCE_MAP.md`。下一阶段优先审计 `scheduler.py` 的新作业放置、运行中作业的资源优化，以及它们和 `db_querier.py`、`resource_interface.py` 的交接。
- 运行命令和复现证据见 `RUN_GUIDE.md`、`REPRODUCIBILITY.md` 和 `SHA256SUMS.txt`。
