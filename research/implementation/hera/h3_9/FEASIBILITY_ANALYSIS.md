# 调度前可行性分析

所有真实比较使用共同 IndexedResourceLedger 校验。表中超额是 GPU-only 理论参考在任一节点的瞬时最大值，CPU 与 RAM 分别取峰值。约束正确性与 reference schedule 的质量分开判断。A 保留纯 CPU 竞争，C 保留 CPU/RAM 互补，两组均存在逐作业完整硬可行排程。B 有合成 RAM 见证，证据门要求真实配置差异，未进入正式对比。D 在 A/C 整批验证后才运行。

| 输入 | 仅 GPU 参考最大 CPU 缺口 | 最大 RAM 缺口 | 放行结果 |
| --- | ---: | ---: | --- |
| A1 | 4000m | 0 GiB | PRIMARY_CPU |
| A2 | 4000m | 0 GiB | PRIMARY_CPU |
| A3 | 4000m | 0 GiB | PRIMARY_CPU |
| B1 | 0m | 16 GiB | RAM_EVIDENCE_GATE_DESIGN_ONLY |
| C1 | 8000m | 28 GiB | PRIMARY_JOINT_HOST |
| C2 | 7000m | 28 GiB | PRIMARY_JOINT_HOST |
| C3 | 8000m | 28 GiB | PRIMARY_JOINT_HOST |
| D1 | 5000m | 12 GiB | DEFERRED_UNTIL_A_AND_C_VALIDATED |


A 的 wide 使用 5000m，单幅 6000m 父节点还剩 1000m 和两张空 GPU。空 GPU 能容纳一张或两张卡的形态，但任何 lean 需至少 1500m，若仍有同 SKU 等待作业，该时段就是 Host 阻断见证。四个 1500m lean 可以同节点运行，2000m 档位最多三个。

C 的 low-v100 双卡合计 3000m/20 GiB，可以放 n0，超出 n1 的 12 GiB。middle-v100 双卡合计 6000m/4 GiB，可以放 n1，超出 n0 的 4000m。n3 的 GPU 有四槽，两种双卡形态分别受 RAM 或 CPU 阻断。n2 的 A100 不匹配 v100 作业。由此既存在真可行的任务—节点互补，也会因一个已启动配置改变另一任务的可行域。这里的容量和需求是仿真合同。

两种主比较均有 CPU 准入可能改变 GPU 配置。C 还具有不同节点类型的搭配条件。可行性证明只说明受限结构和可安排的候选，原生策略同样可以做出一些最优选择。绩效胜负由冻结回放决定。 [全矩阵、每个 plan 的准入缺口和等待前置结果](results/preflight/)
