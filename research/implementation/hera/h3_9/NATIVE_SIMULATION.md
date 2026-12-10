# 独立原生模拟

Arena 和 Rubick 各运行一次 H3.8 已验证的原生入口。两次运行保留各自上游 workload、性能模型、虚拟时钟、执行步进和终止条件，单独归档。两边的规模和训练工作量不同，JCT 仅报告各自运行结果。

| 运行 | 作业完成 | 平均 JCT s | P50 s | P95 s | 平均首次等待 s | Makespan s | 调度墙钟 ms | 整次运行 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arena 原生 | 12/12 | 550.00 | 600.00 | 600.00 | 75.00 | 900.00 | 22.98 | 20.40 |
| Rubick 原生 | 4/4 | 292.80 | 262.80 | 322.80 | 30.00 | 382.80 | 6.49 | 18.72 |

P50/P95 使用最近秩。Rubick 的分位数、等待和 makespan 由归档的 arrival、first allocation、completion 重算，其调度墙钟只覆盖 `MorphlingPolicy.optimize`。Arena 的墙钟覆盖 `Scheduler.schedule` 内部执行进度和完成更新。两种统计上下文不同。

## Arena

固定提交 `87b09e9109158e351803a940ef089b75d581485a`。调用上游 Simulator 和 Crius，打开原生 AP，使用现有原生迭代语义。最终 8 张 GPU 回到空闲池。GPU 槽预约积分占比为 91.67%，原生 CPU/RAM 预约统计为 UNKNOWN。 [原生逐作业、GPU 分配和轮次](results/native/arena.json) · [原始日志](results/NATIVE_ARENA.log)

## Rubick

固定提交 `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`。使用上游 `Cluster.step`、`MorphlingPolicy` 和 artifact ViT traces、公开性能模型。4 个作业各计 32 个原生步。最后一个作业在 382.80 s 生成完成时刻。原生数据结构终止时仍保留 `vit-d` 的上次 GPU 映射，因此归档保留该映射，原生运行的资源清空状态标为未验证。透过共同硬准入提交的 22 场则各自检查了实际模拟 lease 账本归零。 [原生逐作业、轮次和终态](results/native/rubick.json) · [原始日志](results/NATIVE_RUBICK.log)

两个原生入口都保留上游源码。共同运行的 SKU 分区适配、有界节点回退和使用 HERA 实际模拟租约后的反馈均属共同协议。 [原生与适配能力边界](BASELINE_CAPABILITY_MATRIX.md) · [复现](H3_9_SUMMARY.md#复现)
