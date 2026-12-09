# 候选目录与画像身份

复用原 `WorkloadFingerprint`。模型及版本、图摘要、输入形状、数据类型、优化器和训练语义来自 workload。GPU SKU、数量、DP／TP／PP、batch、ZeRO、后端和版本、运行选项摘要继续由 `ExecutionPlan` 绑定。新增 `PlanFingerprint` 以 workload ID、plan ID、GPU 配置 ID、来源系统和版本定位画像。

`CandidateTemplate` 保存静态、按角色和 rank 表达的 CPU、RAM、VRAM、PCIe 与网络证据。真实画像须显式提供适用放置集合。只有明确的合成或模拟来源可使用模板级放置适用性假设。`CandidateInstance` 包含具体位置、GPU ID 和 generation。热路径缓存不可变的已绑定位置与需求，作业 owner 仍在每次绑定时单独关联。可行性缓存按资源 generation、拓扑与绑定失效，并对已占用或释放的 owner 单独检查。
