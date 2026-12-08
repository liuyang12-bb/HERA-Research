# HERA Research · Phase A0.0

Arena EuroSys 2026 的官方源码、Windows CPU-only 仿真环境与最小调度实验。

- [验收报告](research/audit/arena/PHASE_A0_0_SUMMARY.md) 汇总官方版本、环境、画像及每个策略的结果。
- [下载记录](research/audit/arena/DOWNLOAD_MANIFEST.md) 保存仓库来源、许可证、固定提交及上游 gitlink 状态。
- [主机环境](research/audit/arena/HOST_ENVIRONMENT.md)、[依赖审计](research/audit/arena/DEPENDENCY_AUDIT.md) 与 [画像概览](research/audit/arena/PROFILE_DATABASE_OVERVIEW.md) 记录本地环境和数据覆盖。
- [运行指南](research/audit/arena/RUN_GUIDE.md) 提供环境重建与仿真命令，[复现记录](research/audit/arena/REPRODUCIBILITY.md) 列出输入、运行历史和校验文件。
- [源码地图](research/audit/arena/INITIAL_SOURCE_MAP.md) 定位输入、调度、画像查询及资源分配入口。

官方源码在 `upstream/arena/`，环境锁在 `environment/arena/`，复跑会在 `experiments/smoke/` 生成日志与结果。GPU Runtime、真实训练及通信 profiling 留待具备实验硬件后的阶段。

## 获取源码

```powershell
git clone https://github.com/liuyang12-bb/HERA-Research.git
Set-Location -LiteralPath 'HERA-Research'
git submodule update --init -- upstream/arena
```

`upstream/arena` 指向 [Arena 官方仓库](https://github.com/sjtu-epcc/arena)，固定版本为 `87b09e9109158e351803a940ef089b75d581485a`。环境重建和实验命令见 [运行指南](research/audit/arena/RUN_GUIDE.md)。公开版包含研究代码、复现配置、审计报告和报告中的汇总指标。
