# Rubick 官方策略接入

使用公开固定提交 `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`。适配器从该子模块导入官方 `JobInfo`、`NodeInfo` 与 `MorphlingPolicy`。每次策略调用保存官方函数名、源码相对路径、源码 SHA256、前一轮分配、输入 job 状态、策略返回值和调用耗时。[适配器源码](../../../../adapters/rubick.py) · [固定上游策略](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py)

## 官方策略 smoke

先通过官方 `Model` 的 CPU 分析路径与 `PerformanceModel.get_plan_with_fixed_res()` 取得 ViT、batch 64、每 GPU 线程画像索引 1、带宽类别 0 的一／两卡预测点。策略在两点都选出 `(DP, ga, zero-dp)`。模型估计分别为 557.15 与 903.19 samples/s。调用方提供 12 个标称 CPU 单位、32 个标称内存单位和 1 → 2 → 2 张在线卡。三次调用 `MorphlingPolicy.optimize()`，单作业实际收到 1 卡、2 卡，然后在离开活跃集合后分配表归零。两次有活跃作业的轮次都返回空 CPU 与 mem 分配表。这个测试覆盖普通模型的原生准入、扩容与分配清理。GPU 数变化是测试输入，性能值来自分析模型。[官方 smoke 原始结果](results/rubick-native-smoke.json) · [官方性能模型](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py)

## Rubick-artifact + shared admission

| 接口 | 投影 |
| --- | --- |
| `JobInfo` | 每个已到达、未完成作业都有提交时间、年龄、实际已执行 optimizer steps、当前有效吞吐和剩余工作。已执行步数进入官方 `steps` 字段，剩余步数作为接入字段留档。该固定版的普通策略按性能矩阵计算 slope。 |
| `NodeInfo` | 四台物理形状的模拟节点，映射为 0–3。节点 4–7 为零资源占位，满足上游写死的普通节点枚举。 |
| 性能矩阵 | 官方普通路径读取 `[GPU 数][1][0]`。每个卡数预先选定一条合成画像行，使用 `global_batch / step_s` 的 samples/s。GPU 索引 3–8 饱和到两卡已知点，用于上游 slope 查询，分配仍受两卡节点约束。待调度作业的负索引 slope 查询沿用官方矩阵的 -1 哨兵。 |
| 上轮输入 | `gpu/cpu/mem` 是实际运行 lease 对应的重复节点 ID 列表。计划标签只使用已接受计划。已完成作业从活跃状态剔除。 |
| 准入 | 按原生提案顺序，绑定其指定节点和计划。共享账本验证 GPU、VRAM、CPU 与 host RAM 后原子提交。拒绝保留检查原因与 PENDING 状态，下次只反馈真实 lease。 |
| 初始放置与执行 | 两边都执行已准入计划，按指定 optimizer steps 和步时完成。共同执行采用非抢占语义。Rubick 提出的运行中调整会留下 `RUNNING_CHANGE_UNSUPPORTED` 记录，原 lease 继续执行。 |

共同回放中的 Rubick CPU 记账单位定义为 **500 millicores**，内存单位定义为 **1 GiB**。这是合成资源单位映射。每 GPU 的线程画像索引仍是官方性能矩阵的索引，二者独立。普通路径更新 GPU 与策略标签，其 CPU/mem 输入仍以共享 lease 回读为准。3D 路径原生比例按 GPU shape 写名义 CPU/mem，GPU 数为 1、2、8 时每卡按 4 个 CPU 单位记账。本轮工作负载的 3D 路径、Kubernetes Controller、设备拓扑和运行中重配置都在验证范围之外。[原审计](../../../audit/rubick/MORPHLING_POLICY.md) · [原资源账本审计](../../../audit/rubick/RESOURCE_LEDGER.md)

共同执行层未为 Rubick 重新搜索节点、CPU 档位或内存配置。原始策略只能读取每 GPU 数预先绑定的一个普通计划。完整合成目录中的低资源单卡备选由 HERA 搜索。这一菜单差异和共同非抢占执行约定均影响结果解释。回归测试通过真实 `optimize()` 构造 CPU 拒绝，随后再次调用时确认旧分配为空、作业仍待调度、账本未产生 lease。[共同回放](COMMON_RESOURCE_REPLAY.md) · [回归测试](../../../../tests/hera/test_h2_9_2_common_resource_replay.py)
