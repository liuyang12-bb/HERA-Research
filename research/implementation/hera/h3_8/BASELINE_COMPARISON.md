# 共同对照与原生模拟

两个共同协议场景均用 4 节点、每节点两张虚拟 RTX 3060 Laptop GPU、原始训练配置的 30 个 optimizer steps 和同一事件堆。tight24 为 H3.7 的 24 个同刻到达作业，保持 12/6/6 的低中高配比。staggered48 将冻结的错峰批次复制为 0、5、12 s 各 16 个作业，共 24/12/12。staggered48 节点有 3 GiB Host RAM，三类作业分别预约 1、1.5、2 GiB，同一类型的 normal 与 lean 使用相同 RAM。该内存结构为合成合同。CPU 父池维持每节点 10000、normal 10000、lean 5000。步时由 H3.5/H2.6 匹配单跑证据输入，无额外共置降速。模拟资源值不提供真实部署认证。 [冻结配置和画像来源](../../../../experiments/hera/h3_8/inputs/manifest.json)

运行前用共同硬门验证不同类型、不同计划的两作业组合。两场所有计划均可独占运行，normal 阻止同节点再预约。tight24 任何双 lean 均可共置，staggered48 高敏感 lean 与低敏感 lean 可占同节点，两个高敏感 lean 会超出 3 GiB。makespan 乐观下界用每作业到达加最短时间、GPU 总工作、父池总工作和 Host RAM 总工作除以对应容量的最大值。tight24 的 normal/lean 下界为 63.361/36.302 s，staggered48 为 126.722/72.604 s。它们没有处理全部放置与顺序限制。 [tight24 可行性与下界](results/controlled/tight24/preflight.json) · [staggered48 可行性与下界](results/controlled/staggered48/preflight.json)

## 共同协议

Arena-Crius-admission 和 Rubick-artifact 各提供两个固定的同卡数计划视图，并保留原生策略核心和既有有界回退。这两个适配器按当前状态提出 GPU 节点和计划，统一的 HERA 硬门提交它们可用的配置。Rubick 的 RAM 记账单位设为精确的 512 MiB，以覆盖 1.5 GiB 档位。父 CPU 预约独立于原生物理 CPU 记账。原生普通视图只能为某工作负载及 GPU 数提供一个计划。共同固定菜单中加入 HERA 的同菜单对照，完整菜单中的 HERA-local 和 HERA-queue 单独解释。固定视图基线的性能输入与同计划的 HERA 时间完全相同。没有将原生 Simulator 的时钟叠加到共同时间。

所有 16 场均完整完成，admission rate 为 100%，最终账本为空。下表时间为模拟秒，P95 用最近秩。调度开销为未计入模拟时间的本机核心墙钟毫秒。预算列报告发生任一时间或候选/回退计数切断的调度轮数 / 总调度轮数。确定性协议关闭实际墙钟截断。搜索检查、初始化、端到端和内存保留在汇总。 [24 作业完整指标](results/controlled/tight24/summary.json) · [48 作业完整指标](results/controlled/staggered48/summary.json)

## 原生模拟

| 系统 | 驱动方式 | 原生输入与时间 | 本轮完成 |
| --- | --- | --- | ---: |
| Arena | 官方 Simulator 装配集群，Crius `Scheduler.schedule` 推进 | 4×2 V100、12 个 BERT-760M 作业，原生 AP 与 300 s 轮 | 12/12 |
| Rubick | 官方 `Cluster.step` 和 `MorphlingPolicy.optimize` | 8×2 GPU、4 个 ViT，档案模型和 60 s 轮 | 4/4 |
| HERA | 独立 CLI、事件堆、真实共享租约 | 混合 SKU 拓扑示例，以及 24 个实测单跑画像作业的 bounded 核对 | 3/3 和 24/24 |

原生 Arena 和 Rubick 的平均 JCT 分别为 550.000 s 和 292.803 s。工作量、步时、原生执行模型和容量不同，这两项原生值只用于检查各自的执行链。Rubick 原生在末轮无未完成作业时跳过重新分配，原始 `alloc_result` 仍残留 `vit-d` 的 GPU 条目，已按原样归档。共同协议中的 Rubick 由共享账本执行实际释放，两组均归零。 [Arena Native](results/native/arena.json) · [Rubick Native](results/native/rubick.json) · [HERA bounded 独立运行](results/native/hera_bounded/simulation.json)

![共同协议 JCT](results/figures/jct.png)

![紧张场景逐作业时间线](results/figures/timeline.png)

![各策略的 GPU、父 CPU 和 Host RAM 预约](results/figures/reservations.png)

![两个小场景的调度开销](results/figures/scheduler_overhead.png)

图中的两种规模同时改变了到达节奏和比较中的 RAM 合同。该图描述本批次观测，不能由两个点推导规模复杂度或千作业性能。

## 逐场指标

| 范围 | 策略 | 平均 JCT | P95 | Makespan | 首次等待 | 执行 | GPU | CPU | 父池 | RAM | 调度 ms | 预算触及 / 轮 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tight24 | HERA-queue | 25.659 | 41.924 | 45.142 | 14.049 | 11.610 | 77.2% | 38.6% | 85.3% | 19.3% | 974.38 | 0 / 15 |
| tight24 | HERA-local | 26.592 | 45.929 | 48.998 | 15.498 | 11.094 | 67.9% | 34.0% | 82.9% | 17.0% | 42.89 | 0 / 12 |
| tight24 | Arena-normal | 35.394 | 63.445 | 64.371 | 24.833 | 10.560 | 49.2% | 24.6% | 98.4% | 12.3% | 257.78 | 12 / 26 |
| tight24 | Arena-lean | 23.900 | 37.877 | 41.733 | 11.799 | 12.101 | 87.0% | 43.5% | 87.0% | 21.7% | 18.46 | 0 / 8 |
| tight24 | Rubick-normal | 35.394 | 63.445 | 64.371 | 24.833 | 10.560 | 49.2% | 24.6% | 98.4% | 12.3% | 314.89 | 15 / 28 |
| tight24 | Rubick-lean | 23.900 | 37.877 | 41.733 | 11.799 | 12.101 | 87.0% | 43.5% | 87.0% | 21.7% | 86.03 | 6 / 12 |
| tight24 | HERA-fixed-normal | 35.394 | 63.445 | 64.371 | 24.833 | 10.560 | 49.2% | 24.6% | 98.4% | 12.3% | 30.23 | 0 / 17 |
| tight24 | HERA-fixed-lean | 23.900 | 37.877 | 41.733 | 11.799 | 12.101 | 87.0% | 43.5% | 87.0% | 21.7% | 22.33 | 0 / 8 |
| staggered48 | HERA-queue | 39.249 | 64.987 | 84.128 | 27.584 | 11.665 | 83.2% | 41.6% | 90.8% | 72.3% | 5256.92 | 0 / 38 |
| staggered48 | HERA-local | 41.989 | 72.252 | 91.238 | 31.005 | 10.984 | 72.2% | 36.1% | 90.3% | 61.3% | 108.26 | 0 / 28 |
| staggered48 | Arena-normal | 62.994 | 113.796 | 133.821 | 52.434 | 10.560 | 47.3% | 23.7% | 94.7% | 39.8% | 1081.38 | 55 / 79 |
| staggered48 | Arena-lean | 36.942 | 63.182 | 79.509 | 24.841 | 12.101 | 91.3% | 45.7% | 91.3% | 80.4% | 86.59 | 0 / 30 |
| staggered48 | Rubick-normal | 62.994 | 113.796 | 133.821 | 52.434 | 10.560 | 47.3% | 23.7% | 94.7% | 39.8% | 1592.15 | 66 / 84 |
| staggered48 | Rubick-lean | 36.803 | 60.839 | 79.609 | 24.702 | 12.101 | 91.2% | 45.6% | 91.2% | 80.3% | 834.62 | 45 / 61 |
| staggered48 | HERA-fixed-normal | 62.994 | 113.796 | 133.821 | 52.434 | 10.560 | 47.3% | 23.7% | 94.7% | 39.8% | 102.51 | 0 / 42 |
| staggered48 | HERA-fixed-lean | 36.815 | 60.839 | 79.609 | 24.714 | 12.101 | 91.2% | 45.6% | 91.2% | 80.3% | 77.23 | 0 / 33 |
