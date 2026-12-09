# 小规模共同资源回放

## 固定输入与执行边界

每场使用 4 节点 × 2 GPU，同一模拟 SKU，每卡 16 GiB VRAM。12 个作业使用同一到达顺序、optimizer steps、工作负载身份和每计划性能输入。数据来源统一为 `SYNTHETIC_FIXTURE`。global batch 固定 64、microbatch 固定 16。单卡 DP=1 且累积 4 次，双卡 DP=2 且累积 2 次，两者都执行相同定义的 optimizer step。

| 计划 | GPU | CPU 总额 (m) | Host RAM 总额 (GiB) | VRAM/卡 (GiB) | 步时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu-fast | 1 | 3500 | 7 | 10 | 4 |
| cpu-lean | 1 | 1500 | 5 | 9 | 5 |
| cpu-wide | 2 | 4000 | 10 | 7 | 3.5 |
| ram-fast | 1 | 2000 | 12 | 10 | 5 |
| ram-lean | 1 | 1500 | 4 | 8 | 6 |
| ram-wide | 2 | 4000 | 14 | 7 | 4.5 |

roomy 四节点均为 9,000m CPU 与 32 GiB。CPU-tight 仅将 n2、n3 降到 3,500m。RAM-tight 仅将这两节点降到 12 GiB。首次 roomy 联调后，在两类紧张场景首次运行前完成了容量检查。原草案允许每个双卡计划在所有空节点独占运行。最终冻结配置保留两个能运行全部计划的节点，并让另外两个节点触发所需的容量边界。作业、步时、计划资源、权重与预算均按同一输入执行。RAM 只以逐节点容量及每计划工作集建模。[冻结配置](../../../../experiments/hera/h2_9_2/design.json)

HERA 使用 H2.8 ScalableScheduler，启用显式 `deterministic_replay`，需求探针是两个工作负载各一类固定探针。Rubick 由官方 `MorphlingPolicy.optimize()` 提出 GPU 和节点，执行器对指定计划做硬准入。双方使用同一 IndexedResourceLedger 和事务校验。等待者在到达或释放时重新调度。执行路径采用非抢占语义；开始后持续保留 lease 至完成。各轮的资源核对旁路仅用于日志审计，独立于策略评分和计时。

## 结果

| 条件 | 策略 | 提交 / 启动 / 完成 | 平均 JCT (s) | 首次等待均值 (s) | Makespan (s) | GPU / CPU / RAM 占用 | 调度墙钟 / CPU (ms) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| roomy | HERA | 12 / 12 / 12 | 135.67 | 68.17 | 227.50 | 89.01% / 39.56% / 34.18% | 25.17 / 46.88 |
| roomy | Rubick + shared admission | 12 / 12 / 12 | 135.67 | 68.17 | 227.50 | 89.01% / 39.56% / 34.18% | 46.17 / 31.25 |
| cpu-tight | HERA | 12 / 12 / 12 | 122.33 | 46.46 | 182.00 | 86.47% / 55.13% / 37.77% | 23.95 / 31.25 |
| cpu-tight | Rubick + shared admission | 12 / 12 / 12 | 242.58 | 175.08 | 432.50 | 46.82% / 29.97% / 17.98% | 55.01 / 15.62 |
| ram-tight | HERA | 12 / 12 / 12 | 125.75 | 48.71 | 208.00 | 79.51% / 35.46% / 39.23% | 23.99 / 31.25 |
| ram-tight | Rubick + shared admission | 12 / 12 / 12 | 157.50 | 90.00 | 286.00 | 70.80% / 31.47% / 39.55% | 47.72 / 46.88 |

roomy 的两套策略都用双卡计划排空相同作业集合，平均 JCT 和 makespan 持平。CPU-tight 中 HERA 共选七次单卡计划，Rubick 的 23 次硬门拒绝皆来自 CPU。RAM-tight 中 HERA 共选四次 `ram-lean` 和两次 `cpu-fast`，Rubick 的 9 次硬门拒绝皆来自 host RAM。Rubick 两组最终仍以双卡计划排空。每组 HERA 分别评估 57、39、44 个候选。Rubick 官方策略未提供同口径候选计数。墙钟与进程 CPU 值反映不同策略的测量边界；进程 CPU 计时受 Windows 采样粒度影响。

全部提交作业完成时，JCT 以提交至完成计，makespan 以首提交至末完成计。首次等待以提交至首次分配计。GPU、CPU、RAM 占用为资源预留积分除以容量时间，详细的 GPU-slot·s、millicore·s 与 byte·s 保存在 JSON。调度开销保留外围总值与各子阶段；探针旁路核验独立于总时间。若一次回放未排空，JSON 保留未完成和剩余占用，并将整个提交集合的 JCT 与 makespan 标记为 UNKNOWN。

## 逐作业与证据边界

- **CPU-tight**。在 5 s，HERA 的 n3 已运行 j03 的 `ram-fast`，占 2,000m CPU，剩余 1,500m 和一张卡。j04 的 `cpu-fast` 需 3,500m。HERA 选择 1,500m、每步 5 s 的 `cpu-lean`，5 s 启动、85 s 完成。Rubick 在 0 s 已提出把 j02/j03 分别以双卡放入 n2/n3，两个 4,000m 提案均被 3,500m 的硬门拒绝。它对 j04 最终在 133 s 以双卡启动，189 s 完成。[HERA CPU-tight](results/hera-cpu-tight.json) · [Rubick CPU-tight](results/rubick-cpu-tight.json)
- **RAM-tight**。HERA 在 0 s 将 j03 以 `ram-lean` 放到 n3。该计划需 4 GiB，留出的主机内存容纳了 5 s 到达、需 7 GiB 的 j04。69 s j04 完成后，j06 的 12 GiB `ram-fast` 仍无法与 j03 同驻 n3。HERA 给 j06 选择 4 GiB `ram-lean`，69 s 启动、165 s 完成。Rubick 的初始 j03 双卡提案需 14 GiB，高于 n3 的 12 GiB；它后来在可容纳节点启动 j03。这里能看到速度、工作集和初始放置同时改变。[HERA RAM-tight](results/hera-ram-tight.json) · [Rubick RAM-tight](results/rubick-ram-tight.json)
- **roomy**。双方均选用两类双卡计划各六次。两种 trace 的 GPU、CPU、RAM 积分和 227.5 s makespan 均一致。[两组结果](results/summary.json)

当前对照包含两种策略可见动作的差异。Rubick 普通路径在同一卡数只读取固定一档，HERA 可在同一卡数选择 lean。共享 gate 对双方实行相同硬资源约束，Rubick 拒绝后维持待调度状态。固定容量、SKU 和合成性能只用于机制验证，比较值不外推为真实训练或集群效应。没有校准缺页、swap、带宽干扰和重配置代价。HERA 的 bounded 模式在单独 smoke 中检查。

[原始结果与日志](results/) · [机器可读摘要](results/summary.json) · [Rubick 状态映射](RUBICK_INTEGRATION.md)
