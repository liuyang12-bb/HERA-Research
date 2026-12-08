# 性能模型适用域

| 维度 | 源码行为和误差 |
| --- | --- |
| 图、batch、dtype | 每模型常量和固定字节因子。应用字段 `local_bsz` 直接出现在吞吐分子中。数据未为所有行保存模型架构哈希、软件 build、数据类型和 microbatch。 |
| GPU/CPU | DP 均匀分片，按经验基准缩放。3D 以首节点 GPU 数代表每节点。CPU optimizer 理想线性依赖每卡线程数。真实 cache、NUMA、频点、并发和输入 pipeline 都未定量建模。 |
| 通信与 overlap | b=0 对应 NVLink 类，b>0 固定为 2。3D 单用 20 和 B_nvlink。PCIe 独立参数。soft overlap、定额 swap 和常数成本在新规模/拓扑只能作为预测。 |
| 显存、主机内存、带宽 | max atom batch 是 GPU 候选可行性阈值。主机 mem 是另一组 request/账本字段。GPU fabric / PCIe / Host RAM bandwidth 要分别验证容量和速率。 |
| 轨迹近似 | `get_throughput` 精确键首行、缺计划时 GA fallback、缺布局时聚合/插值。插值可能跨 plan。超过插值域可产生 NaN。 |
| 切换 | Simulator 针对位置变化给 260 秒延迟。CPU 路径没有真实回滚、训练状态迁移或处置 orphan Pod 的测量。 |

HERA 迁移需把 validity domain 与各种计量的单位一起保存。GPU 上至少核验不同 GPU SKU、Offload 的 CPU/RAM/PCIe 扫描、跨节点放置和重配置。[pred_throughput.py:47](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L47-L247) [applications.py:102](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/applications.py#L102-L130) [job.py:218](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/job.py#L218-L234)
