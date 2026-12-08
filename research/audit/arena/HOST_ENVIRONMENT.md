# 主机环境

Phase A0.0 在 Windows x64 主机上完成 CPU-only 仿真。项目使用 Micromamba 管理独立的 Python 3.13.9 环境，底层库和求解器以环境锁为准。Git 用于获取固定版本的 Arena 上游代码。实验在原生 Windows 环境中运行。

本地硬件清单、安装路径与磁盘快照保存在研究工作区。重建命令见 [运行指南](RUN_GUIDE.md)，验证过的依赖见 [依赖审计](DEPENDENCY_AUDIT.md)。
