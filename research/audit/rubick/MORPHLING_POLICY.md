# MorphlingPolicy 的决策范围

`optimize()` 从上轮分配剔除非活跃作业，按节点聚合 GPU/CPU/mem 资源表。先按 GPU slope 升序做准入，并把 SLA 任务提到前面。普通任务尝试单节点，Llama7/Llama30/T5-3B 按注册表放置。随后做节点内升配，再尝试 3D 模型升配。[morphling.py:18](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L18-L125)

| 问题 | 实际行为 |
| --- | --- |
| 联合优化 | 普通准入与扩容固定 `[g][1][0]` 预测切片。CPU 线程/名义带宽在预测网格中存在，主循环只使用 GPU 差分和该切片的策略。 |
| RAM | 普通路径主要改 GPU/plan。3D 路径维护三份分配列表，但 `_fit_gpu_3D` 仅比较 GPU free，随后按默认比例扣 CPU/RAM。没有全局硬约束或独立资源收益优化。 |
| 竞争与排序 | 准入 slope 升序，剩余 GPU 扩容 slope 降序。SLA 有 1.5 容差判断，age 超 200000 的 slope 设 1e9。 |
| 失败与回收 | 局部候选失败试下一个节点或布局，3D 用 deep copy 试探后交新表。轮次重建会清除死亡作业资源条目。 |
| 资源碎片 | 普通节点按余卡降序，偏向保留节点。3D 形状各段从大到小，节点从最小空余 GPU 的 heap pop，选其能容纳的段。 |

[morphling.py:127](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L127-L211) [morphling.py:309](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L309-L362) [morphling.py:389](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L389-L496)

默认固定版的 donor `if "llama" or "3B" in targeted_job ...` 恒真，所在 GPU 让渡路径始终 continue。`adapt_execution_plan()` 改 GPU/plan 时不会更新已有 CPU/mem。`Counter` 相减截断非正数，过量账本可能被隐藏；Simulator 的轮末断言只看 GPU。[morphling.py:230](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L230-L250) [morphling.py:321](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/policy/morphling.py#L321-L337) [simulator.py:99](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/simulator.py#L99-L114)
