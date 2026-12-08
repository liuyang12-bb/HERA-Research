# 实验 D · 基线对照

| 策略 | 排序 | 遇到首选硬失败或未知 | 最终准入 |
| --- | --- | --- | --- |
| GPUOnly | 迭代时间、GPU 数、SKU、GPU 可用性，再稳定打平 | 本轮保留首选的诊断结果，作业排队等下一轮 | 共享检查器 `PASS`，H2.1 reserve + commit |
| Sequential | 与 GPUOnly 相同的完整排序 | 依次试下一个 GPU 可见且有时间证据的候选，选首个 `PASS` | 同上 |
| HeraJoint | 完整可行性过滤后用进度、CPU/RAM/带宽费用和碎片费用排序 | `FAIL` 和 `UNKNOWN` 不参与评分 | 同上 |

每个合成场景 10 个不同的作业到达序列。每个序列复用同一份库存快照、同一到达时间与作业顺序、同一有效候选清单、同一份证据和相同的模拟执行时间语义。GPU、CPU、RAM、NUMA、PCIe 和网络预算随库存一起复用。每次回放比较完整的候选 ID 序列，ID 绑定 Plan、GPU、节点资源及性能值；同时校验账本。策略改变前序放置后，在后续调度轮读取各自运行自然形成的剩余资源。联合策略使用固定的合成需求探针池，试放时只读取当前剩余资源。

GPUOnly 是单首选诊断。它与 Sequential 的区别在于当轮是否遍历失败首选后的备选项；对比报告将这一影响与联合费用影响分开解读。两者比较 GPU 曲线时使用同一全局 optimizer-step batch。HeraJoint 与 Sequential 的差异集中在多项可部署候选之间的取舍。报告所称三种基线均为 HERA 的策略，Arena 和 Rubick 画像另行回放。

竞争场景第 0 个序列中，`cpu-choice` 在 2 秒到达。首选 A100 的 RAM 要求为 10 GiB，而每个 NUMA 池容量为 8 GiB。GPUOnly 本轮暂缓，在 A100 GPU 变为不可用后的 4 秒才开始 A40 `fallback`。Sequential 当轮检查后续候选，在 2 秒切换到 A40 `fallback`；Joint 当轮同样选择可部署 A40。完整尝试顺序、检查失败的资源域、分配租约、GPU/CPU/RAM 使用和剩余量见 [竞争详情](../../../../experiments/hera/h2_2/results/competition_synthetic.json)。

实验 A 用公开的固定配置比较 CPU 档位偏好，和本页的真实账本准入实验分开。所有公开档位的完整安全准入状态为 `UNKNOWN`。
