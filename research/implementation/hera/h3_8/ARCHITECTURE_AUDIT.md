# H3.8 架构审计

远端 main 为 `743be1ac47f78a67e26eedec3faef272243ab284`。main 是 H3.7 的祖先，左右提交差为 0/46。阶段祖先链为 `1ebc8aec…`（H3.4）、`98a4cb8f…`（H3.6）、`9142b9b2…`（H3.7）。以核对远端后最新的 H3.7 为工作起点。Arena 固定 `87b09e9109158e351803a940ef089b75d581485a`，Rubick 固定 `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`。

| 现有模块 | 当前职责 | H3.8 处理 |
| --- | --- | --- |
| `hera/scheduler/scalable.py` | `schedule` 从 IndexedJobQueue 获取当前可重试作业，使用 SearchBudgetManager、AnytimeSearch，最终 reserve-and-commit | 保留旧分支。新联合策略使用同一轮预算、账本和队列状态 |
| `hera/catalog`、`hera/search`、`hera/index` | 画像身份、候选枚举、分数、拓扑索引、缓存 | 继续由调度层负责。新有界选择器放入 `hera/search` |
| `hera/ledger`、`hera/resources` | 解析具体 GPU/NUMA/链路 claims，核对 CPU、RAM、VRAM、父域预算和代数 | 原子预留、提交和释放由原有账本执行 |
| `hera/scheduler/scalable.py::replay` | H2.8 合成跟踪的堆式执行器与历史口径 | 历史入口保留，独立事件引擎有明确事件类型和输出 |
| `experiments/hera/h2_9_2/resource_replay.py::run_prepared` | 条件实验执行器线性找下一时间，处理同刻完成/释放、到达、策略反馈与重试。同步计算工作量乘步时和资源积分 | 历史入口保留，由独立执行器为本阶段提供同一事件协议 |
| `benchmark` | 原生和共同画像、计量字段、诊断 | 可在实验边界使用。独立入口使用文件和 HERA 库 |
| `adapters/arena_admission.py`、`adapters/rubick.py` | Crius 和 Morphling 原生提案、适配视图、受限回退 | 控制实验通过外部桥接进入新事件引擎 |
| H3.4 | 固定 CPU/RAM 容量、同门准入、HERA/适配基线和图表 | 归档及历史接口保持 |
| H3.5 | Windows Job 控制下的实测来源和匹配重复 | 仅消费已验证测量与哈希 |
| H3.6 | 父级 CPU 预约维度与同卡数固定计划视图 | 继续使用相同单位、硬门及共享 claims |
| H3.7 | 三类 CPU 敏感性、混合 trace、固定配置与自适应消融 | 冻结来源和原始结果用于共同回放 |
| `upstream/arena/simulator.py`、`scheduler.py` | 原生 Simulator 装配集群，Crius 同一轮内推进优化进度、回收和重新调整资源 | 单独进程执行原生模式，保存其原生工作单位 |
| `upstream/rubick/simulator/simulator.py`、`job.py` | 原生 `Cluster.step` 按 interval 更新 job 进度和分配，以 MorphlingPolicy 求解 | 单独进程执行原生步进，不与新事件循环叠加 |

到达、完成、等待、进度和资源积分移入新的 `hera_sim`。模拟器拥有事件时间，调度器拥有配置与放置决策，账本拥有资源状态。历史 H3.4–H3.7 脚本可继续使用各自执行器。
