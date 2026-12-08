# PerformanceModel 的时间与吞吐公式

统一 `throughput()` 用于 DP 家族，也保留 TP/PP 兼容标志。`throughput_3D()` 走布局专用公式。以下按固定提交的计算式。[pred_throughput.py:47](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L47-L155) [MLSys 论文](https://proceedings.mlsys.org/paper_files/paper/2025/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf)

| 符号 | 输入来源与单位 |
| --- | --- |
| `G,t,b` | GPU 卡数、每卡 CPU 线程数、网络类别/档位，由固定查询点传入。 |
| `P,Q,B` | `ps,seq_hid,local_bsz`。P 在 CPU `build_model` 为参数个数除以 `1024²`，Q 常为 sequence × hidden × layers，B 直接用作整步吞吐分子。 |
| `F,K` | 模型基准前向 F（ms）与模型文件的公开拟合系数。`k_bwd,k_sync` 无量纲，`k_opt,k_os_offload` 将参数尺度映射为 ms，`k_const,k_off,k_swap` 为 ms 时延。 |
| `B_pcie,B_nvlink` | EnvParams 中按模型设定的有效速率，和归一化数据量配套，可用 MiB/ms 理解计算量纲。源码没有逐点物理标定。 |

模拟轨迹的 `iter_time` 按秒处理。拟合的阶段时间和 `output_iter_time=True` 返回毫秒。不同 placement CSV 的辅助时间列缺少统一单位字段。[profile_forward.py:63](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/profile_forward.py#L63-L78) [bert.py:18](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/models/bert.py#L18-L35) [job.py:152](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/simulator/job.py#L152-L216)

记 `L_γ(x,y)=exp(log(x^γ+y^γ)/γ)`。

| 项 | 代码公式、输出及适用范围 | 假设与误差 |
| --- | --- | --- |
| Forward | `F=F0/G`（通常），BERT 2、4、8 卡分别除 1.8、3.2、5.8，其余卡数用 F0。`α_f F` 入总时延，GC 的 α_f=2。 | 经验效率，依赖模型、batch、GPU 架构，不含 kernel/微批细节。[performance_model.py:57](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L57-L89) |
| Backward | `Tb=k_bwd·F`，额外项 `(α_b−1)Tb`。 | 固定比例；当前 DP 变换 α_b=1。[pred_throughput.py:145](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L145-L176) |
| GPU 通信量 | DP `V=8P(G−1)/G`。PP flag 优先时 `V=16Q/1024²，E=16(G−1)Q/1024²`。TP flag `V=32BQ(G−1)/(G·1024²)`。 | 字节因子固定，简化 collective 与张量分块，无网络拥塞项。[pred_throughput.py:228](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L228-L241) |
| 同步与 backward | `C=α_c V / B_gpu`。b=0 取 B_nvlink，其他都取 2。DP `S=L_{k_sync}(C,Tb)`；兼容 non-DP `S=C+Tb+E/30`。 | Lp 为平滑重叠代理，γ 大时趋近 max。与实际通信/计算相位可重叠程度有偏差。[pred_throughput.py:178](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L178-L215) |
| Optimizer | 普通 DP `U=k_opt P`，ZeRO-DP 或 non-DP `U=k_opt P/G`，DP Offload `U=k_os_offload P/(Gt)`，ms。 | non-DP 优先于 zero-type。CPU 工作与线程理想线性、均匀分片，遗漏 cache、频率和 NUMA。[pred_throughput.py:157](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L157-L170) |
| Host transfer | Offload `O=4(P/G)/B_pcie`，其他 O=0。`S'=S+k_off+O` 当 O>0，否则 S。 | PCIe 有效时延代理，H2D/D2H、双向并发和主机带宽均无独立项。[pred_throughput.py:115](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L115-L128) [pred_throughput.py:200](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L200-L247) |
| Swap | `U'=U+k_swap+O`。 | k_swap 对非 Offload 也存在。Offload 的 O 进入两个阶段。log/exp 实值是加法。[pred_throughput.py:131](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L131-L144) [pred_throughput.py:218](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L218-L225) |
| 总迭代/吞吐 | `T=α_fF+(α_b−1)Tb+S'+U'+k_const`，`1000B/T` 为 samples/s。 | T 单位 ms。α 由策略映射。仅在匹配的执行语义/工作负载上比较。[pred_throughput.py:145](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L145-L155) |

## 3D 路径

令 W=节点数、N=首节点卡数、p=PP、q=TP、D=W·N//q//p、m=B//D。外层 `F=base_forward·strategy[2]/p/1.15^q`。`Ttp=32Q(q−1)m·layers/(q·1024²·B_nvlink)`。p>1 时 `Tpp=(16mQ//q)·p/(20·1024²)`，否则为零。DP 通信量 `(8(D−1)P/D)//q/p`，N>q 且 p=W 时除 B_nvlink，否则除 20。总时延 `F+L_{k_sync}(Tdp,k_bwdF)+k_opt P/(pq)+k_const+Tpp+Ttp`。按第一节点大小代表全体，存在 floor 舍入和固定速率。无 CPU、Offload 或 b 传参。[performance_model.py:88](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/performance_model.py#L88-L111) [pred_throughput.py:52](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L52-L93)

## 拟合

`fit_perf_params()` 使用 SciPy bounded minimize 和 Autograd 梯度。损失为同步、优化、整步三项 log-space RMSE 的和，拟合中 b 固定为 0。同步测量损失的额外 backward 使用 `α_f−1`，总迭代式用 `α_b−1`。当前返回 `result.x`，不传播优化成功状态。R0 使用已发布模型参数和 history 系数做复现。[pred_throughput.py:250](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/sched/morphling_sched/pred_throughput.py#L250-L403) [执行证据](CPU_MODEL_PROBE.json)
