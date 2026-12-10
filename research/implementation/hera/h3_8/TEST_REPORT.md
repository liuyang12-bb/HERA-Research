# H3.8 测试报告

最终 CPU-only 套件 **267 通过、1 跳过**，新增 20 项。跳过 H2.8 的千作业压力用例。原生 Arena 源码仍报告一处既有的字符串转义警告。

| 验收范围 | 证据 |
| --- | --- |
| 到达、启动、进度、完成与释放 | 单作业、同刻与错峰、多作业并发、同刻释放先于提交、正延迟重试、完成账本归零 |
| 不完整运行 | Unknown GPU SKU 或 Host 证据、horizon 下运行和未到达作业保留、完整 JCT 为 UNKNOWN、剩余步数分别统计 |
| 资源 | CPU/RAM 在 GPU 仍空闲时阻断、两种 GPU SKU、跨节点 gang、实际 PCIe、NUMA、网络 lease claims |
| 联合搜索 | 两档 plan 的联合选择、连续占用区间校验、复用同轮预算、防止读取未来到达、预算耗尽保留真实回退 lease、滚动处理超过 32、无进展退出、确定性比较 |
| 历史回归 | H3.4 和 H3.6 各 12 作业、H3.7 24 作业的开始/完成/Plan ID/GPU 放置与归档相同。H3.5 六条源记录更新前后重算一致 |
| 小规模实跑 | 独立示例完结，默认协作预算 24 作业全部完成，两场共同比较 16 个完整 episode，Arena/Rubick 原生独立验证 |

复现命令见独立使用说明。 [最终 CPU-only 测试日志](results/TEST_RUN.log) · [历史入口结果](results/HISTORICAL_REGRESSION.log) · [共同轨迹检查](results/verification.json) · [独立运行和测试命令](HERA_SIMULATOR_USER_GUIDE.md)
