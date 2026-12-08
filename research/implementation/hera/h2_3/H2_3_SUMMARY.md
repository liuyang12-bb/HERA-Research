# HERA H2.3 审核摘要

1. **H2.2 的完整集合收益已复现。** 两种策略在 B、C 每条 trace 上都完成全部作业。Sequential → Joint 的平均 JCT，B 为 7.4000 → 6.4375 秒，C 为 6.8800 → 6.6000 秒。平均 makespan 分别为 13.70 → 11.85 秒和 13.60 → 13.10 秒。
2. **既有收益主要来自需求探针的碎片费用。** 原 12 秒窗口的 20 条 trace 中，关闭碎片费用与 Sequential 的逐作业启动/完成时刻和阻塞指标一致。关闭 CPU/RAM 费用与 Joint 一致。硬约束和探针持续使用 CPU/RAM。
3. **两个计划均可行时，选型也会改变。** 两个合成机制例子里，Joint 分别舍弃 CPU 重、RAM 重的快计划，让被竞争资源限制的 peer 从第 3.5 秒提前到第 0 秒启动。整批 makespan 分别从 7.5、8.0 秒降至 4.5 秒。
4. **改善有条件。** 新增 40 对 trace 的 JCT 改善/持平/退化为 15/15/10，makespan 为 13/22/5。CPU、RAM 和混合竞争三组的平均等待、JCT 与 makespan 均下降，各组都出现 JCT 退化。宽松组 4 条 JCT 退化，原因包括进度评分打平后选了更慢的省资源计划。调度开销单独测量，未计入合成逻辑时间。
5. **证据分层。** Rubick 17 条有效公开配置支持线程档位下的 GPU 数投影，部署证据仍为 UNKNOWN。批作业结果采用 SYNTHETIC_FIXTURE，Python 调度开销才是本机实测结果。

**下一步优先任务**是为同一 workload、同一 GPU SKU 的一对真实可行计划采集绑定画像，同时测量 CPU quota、逐节点/NUMA Host RAM 峰值及单跑与并发的每步时间，验证合成实验中决定选型的资源取舍。

115 项 CPU-only 测试通过，其中 11 项为新增。 [完整实验报告与复现命令](EXPERIMENT_REPORT.md) · [固定配置](../../../../experiments/hera/h2_3/design.json) · [逐 trace 与逐作业结果](../../../../experiments/hera/h2_3/results/)
