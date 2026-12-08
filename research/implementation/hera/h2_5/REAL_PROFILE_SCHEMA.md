# HERA H2.5 真实画像 Schema

每条 `MEASURED_TRAINING` 记录对应一个进程级重复，包含独立的 Repeat ID、UTC 时间、原始步骤和采样点、执行控制项，以及 PyTorch、torchvision、CUDA、cuDNN、OS、设备驱动和采集代码摘要。采集来源包括工作负载定义和原始数据文件的 SHA-256。原始 GPU UUID 和 SKU 用来校验同一物理设备。

| 绑定 | 内容 |
| --- | --- |
| Workload ID | 模型架构和源代码、数据内容摘要、global batch、样本顺序、数据类型、优化器和训练语义 |
| Plan ID | Workload 与 GPU 配置，加 microbatch、梯度累积、DataLoader、pin、控制回读和运行时版本 |
| GPU Configuration ID | 单设备 SKU 和 GPU 数；具体物理 UUID 由 placement 固定 |
| Placement ID | 设备 UUID、节点、真实 CPU affinity、OS/驱动，以及单跑、共置或最小测试阶段 |
| Evidence Source / Repeat ID | 采集器代码摘要、记录来源、phase、repeat index 和 seed |

严格适配使用 Python 重新计算 HERA 原生 ID。JSON Schema 约束字段、测量状态和取值形状，语义验证补充重新绑定、重复唯一性、步数据与汇总、训练参数变化及 quota 回读。一个配置出现不同绑定时保留多组，匹配的重复才能求均值、中位数、最近秩 P95、最小和最大。P95 与计量单位与每次运行的步 P95 分开记录。

- 真实 GPU 值包含 PyTorch 已分配与已保留显存峰值、NVML 设备忙时采样、H2D 与训练 CUDA stream 事件区间。设备 busy 包含全部设备活动。
- CPU quota 保留 Windows Job cycles/10000 或 cgroup millicores 的原生单位。CPU time 为稳态段 OS accounting 差值，sampled peak 为进程树区间的 CPU 秒除以墙钟秒。DataLoader worker 计作进程。
- 主机 RAM 记录 trainer RSS、进程树 RSS（共享页可能重复计）、job commit 峰值、显式单微批 pinned 输入 bytes、job commit cap、共置父 Job 峰值和限额。Windows 此路径的 throttling、NUMA 及总 pinned memory 保留 `UNKNOWN`，其 `value` 为 null。
- Warmup 和稳态 wall 分开；optimizer step 报告同步后的 CPU 墙钟，涵盖数据管线、复制、计算和更新。模型使用参数变化验证通路。
- `MEASURED_PROFILE_SIMULATION` 是单独的回放输出分类，模拟账本的配额票据用 `H2_5_ONLY_RESERVATION_FIXTURE`。原始真实观测中的 UNKNOWN 保持原值。

[机器可读 Schema](../../../../experiments/hera/h2_5/profile.schema.json) · [覆盖表](REAL_PROFILE_COVERAGE.csv) · [采集摘要](../../../../experiments/hera/h2_5/results/profile-summary/training_summary.json)
