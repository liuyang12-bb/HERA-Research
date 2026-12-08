# HERA H2.6 资源需求校准

校准单元包含 Workload ID、Plan ID、GPU Configuration ID、Placement ID、Resource Control、软件版本和 Repeat ID。同一绑定还按 A/B/C 和具体压力暴露分组。逐步记录使用 H2.5 兼容的画像格式，并携带 H2.6 的加载等待、工作集、页错误、压力条件及新采集器摘要。真实画像回放只投影 A 的单跑组，不把共置、ballast 或其他版本的画像汇入同一预测。

| 层级 | 本次记录 |
| --- | --- |
| Observed peak | 认证前的单次 allocator、进程树 RSS 或 CPU 采样峰值 |
| Measured average / percentile | 完整匹配重复上的均值与最近秩 P95，原始每步数据另存 |
| Configured limit | Windows Job CPU rate 与内存 commit 上限、PyTorch allocator ceiling。单位与覆盖范围分开 |
| Estimated reservation | 重复 P95 乘 1.25 向上取整，作为离线灵敏度假设 |
| Certified upper bound | 完整 CPU、Host RAM、GPU VRAM 可部署保证均为 UNKNOWN |

使用进程树 RSS 的估计可能重复计算共享页，工作集在内存压力下也会被修剪。Job commit 限额约束一类 OS 记账，allocator ceiling 也只覆盖框架分配器。它们无法分别证明相同 bytes 的物理 Host RAM 与整卡 VRAM 部署上界。pinned 总量、NUMA 和 Windows throttling 不参与数值补齐。 [Windows Working Set 与 Commit](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex) · [Windows Job 累计 CPU / 页错误](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_basic_accounting_information)

留一重复验证将每条有效重复分别作为 holdout，用该绑定剩余重复估计 P95×1.25，再与留出值做有符号、绝对和相对误差比较。只存在一个重复时不给出留一估计。最小样本下最近秩 P95 常等于最大观察；零低估计数也不能当作未来保证。 [需求画像](../../../../experiments/hera/h2_6/results/calibration/resource_demand.json) · [误差汇总](../../../../experiments/hera/h2_6/results/calibration/demand_error_summary.json)

## 校准误差与准入

A 的 12 个身份组、B 成功的 4 个压力档位、C 双进程成功的 4 个模型/干预身份分别校准。共享上下文补充测量使用进程级共享计量，本表不将其误用作单作业预约。百分比为留一预测的绝对相对误差中位数。

| 分组 | 资源 | 留出重复 | 低估数 | 中位绝对相对误差 |
| --- | --- | ---: | ---: | ---: |
| A | CPU 采样峰值 | 60 | 1 | 35.03% |
| A | 进程树 RSS 峰值 | 60 | 0 | 25.24% |
| A | CUDA allocator reserved 峰值 | 60 | 0 | 25.00% |
| B | CPU / RSS / VRAM | 各 11 | 各 0 | 25.19% / 25.17% / 25.00% |
| C 双进程 | CPU / RSS / VRAM | 各 20 | 各 0 | 32.15% / 25.30% / 25.00% |

低估已在 CPU 样本中实际出现。RSS 和 allocator 的零低估只覆盖这里的留出窗口，范围没有包括 RAM 安全中止、长时间运行、跨节点或其他 GPU。这些画像可以提供预测时间和离线预约灵敏度，完整硬准入的可信需求上界仍为 UNKNOWN。
