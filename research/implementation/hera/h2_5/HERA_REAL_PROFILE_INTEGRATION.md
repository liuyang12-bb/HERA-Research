# RealProfileAdapter 接入 HERA

[RealProfileAdapter](../../../../experiments/hera/h2_5/real_adapter.py) 读取 gzip JSONL，重建 H2.1 的 WorkloadFingerprint、ExecutionPlan、GPUConfiguration、NodePlacement，再验证四个标识和测量来源。按 workload、Plan、GPU、placement 和阶段合并不同 Repeat ID。查询同时要求 SKU 和实际 GPU UUID，单跑候选使用 SOLO 数据。训练步值采用同配置重复的步均值中位数，保留所有原始 repeat 来源。

适配器输出 `PlanOption` 与 `EvidenceCatalog`，交给原 H2.2 CandidateGenerator。观测模式的迭代值为 `MEASURED`；RSS 与 PyTorch allocator 水位携带观测值，缺乏认证需求上界。Windows CPU quota 只在原单位中存在，缺部署 CPU 单位证书。严格单 GPU 检查因此保留 `UNKNOWN`，通过观察值无法直接启动作业。

条件回放使用显式单 GPU 预约合同来检查 H2.1 账本与选择行为。它从同一单跑计划的已知原生控制设置产生本模拟所需的票据：

- CPU 票据用仿真中明确的归一化规则。Windows 原生 cycles/10000 × 逻辑处理器数 × 1000，然后按已测是否限定 affinity 的总容量截顶。它描述假设的配额预算。
- Host RAM 票据设为该计划 job commit cap 的 bytes，作为保守的仿真输入。该上限的 OS 口径与物理 RSS 分开。VRAM 票据取计划指定的框架 allocator ceiling；未测得的额外驱动需求仍需证据。
- 模型限定为本地一张 GPU，明确没有受账本管理的集群链路预留。CPU、RAM 或 allocator ceiling 缺值时对应票据为 UNKNOWN。完整原始物理卡号、SKU 和 placement 协同绑定，各条模拟都只有同一 GPU slot。

两种路径共享 H2.1 检查、H2.2 排名和 H2.4 策略。模拟并未将一次水位当作未来物理保证，也没有将同卡时间复用的测量当作独占 slot 的可部署共置。 [原始准入与理由](../../../../experiments/hera/h2_5/results/replay/admission.json) · [条件合同](../../../../experiments/hera/h2_5/replay_contract.json)
