# H3.8 独立模拟器与队列感知调度

HERA 已能直接从 workload 和 cluster 文件运行 GPU 集群仿真。新的事件堆协调到达、决策、启动、训练进度、完成与释放。HERA 调度核心决定计划和放置，真实模拟租约由原有硬门与账本提交。异构 GPU、跨节点 gang、NUMA、PCIe 和网络域经过小示例与定向测试验证。GPU 数量随初始计划选择，当前执行器仍为非抢占式。 [模拟器设计](HERA_SIMULATOR_DESIGN.md) · [使用和复现](HERA_SIMULATOR_USER_GUIDE.md)

| 共同协议 | 作业数 | HERA 队列感知平均 JCT | HERA 局部评分 | Arena / Rubick normal | 最快固定 lean |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU 预约紧张 | 24 | 25.659 s | 26.592 s | 35.394 s | 23.900 s |
| 错峰 CPU/RAM 竞争 | 48 | 39.249 s | 41.989 s | 62.994 s | 36.803 s |

联合策略相对于 HERA 局部评分的平均 JCT 分别下降 **3.51%** 和 **6.53%**，相对 Arena 或 Rubick normal 下降 **27.50%** 和 **37.69%**。相对最好的固定 lean 反而增加 **7.36%** 和 **6.65%**。联合策略分别取得 **41.924 s**、**64.987 s** 的 P95，以及 **45.142 s**、**84.128 s** 的 makespan。它允许个别中、高敏感作业选择稍慢但更容易配对的 lean，并在 48 作业场景实际使用 32 项滚动窗口。固定 lean 拥有更强的初始并发，两个场景均先启动 8 个作业。 [完整 Arena/Rubick 比较、候选与原始结果](BASELINE_COMPARISON.md) · [算法与决策例子](JOINT_SELECTION_DESIGN.md)

开销仍限制该方案的使用。确定性比较中 HERA 的调度时间合计由局部评分的 **42.89/108.26 ms** 增至联合策略的 **974.38/5256.92 ms**，实际候选与影子位置检查由 **62/106** 增至 **8265/37383**。按默认 5 ms/作业、100 ms/轮进行的单次 bounded 运行完成 24/24，45 轮中 36 轮因作业时间预算安全回退，整批平均 JCT 28.219 s。该墙钟驱动样本依赖本机运行条件。**继续使用 `no-fragmentation` 默认策略**，保留 `queue-aware` 和 `completion-no-fragmentation` 两个实验选项。 [bounded 实验记录](results/native/hera_bounded/simulation.json)

纳入 JCT 主表的 16 场共同比较均完成整批作业，真实模拟账本归零。原生 Arena 12/12、Rubick 4/4 单独运行并归档，时间与共同协议分开。H3.4、H3.6、H3.7 历史入口的定向逐作业取样与原归档一致，H3.5 六条原始测量重导入一致。当前步时是 H3.5/H2.6 的真实单跑输入，GPU 复制、CPU/RAM 预约和无额外双 GPU 共置降速是模拟假设。 [历史回归](results/HISTORICAL_REGRESSION.log) · [测试报告](TEST_REPORT.md) · [归档校验](results/SHA256SUMS.txt)

下一项优先工作是减少相同资源日历与放置的重复检查，再用冻结场景验证真实 5 ms 预算下的有效比较率和完整作业集合结果。
