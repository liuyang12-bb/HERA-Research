# Rubick R0 下载清单

| 项目 | 固定值 |
| --- | --- |
| 官方来源 | `https://github.com/AlibabaPAI/reconfigurable-dl-scheduler.git` |
| 审计 Git commit | `80e85248c65c1ae231e2cf8bbfe0918b7af45c98`，提交日 2025-03-17 |
| HERA A0.2 起点 | `de9aef2e35fe229688a81f50016e86eb15935d3f` |
| 研究分支 | `codex/rubick-r0-source-audit` |
| 上游路径 | `upstream/rubick/`，HERA Gitlink 保存固定 commit |
| 树清点 | 427 个跟踪路径。`git ls-tree -r` 未发现内部 gitlink。 |
| 顶层许可 | Apache License 2.0。Top-level LICENSE 的 SHA256 为 `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`。内嵌 Megatron 保留自己的许可证。 |

下载前 `git ls-remote` 核验到官方 `HEAD` 和 `refs/heads/main` 均为指定提交。检出后核验 Git commit 与 worktree status。Windows 文件系统不能创建 3 个包含冒号的历史日志。它们保存在原始 Git 树，可用 `git show HEAD:完整路径` 读取。Windows 使用 sparse index 标记这三项为 skip-worktree，其余文件实际检出。正常文件系统可初始化完整 submodule。[Windows 检出脚本](../../../environment/rubick/checkout_windows.ps1)

- ``artifact/73_cluster_experiment/log/BP_2025-03-08_05:07:05.log``
- ``artifact/73_cluster_experiment/log/Base_2025-03-08_05:06:04.log``
- ``artifact/73_cluster_experiment/log/MT_2025-03-08_05:07:51.log``

当前仓库 README 和内部命名仍使用 Morphling。本文把 Rubick 论文和该 commit 的 Morphling 路径分开引用。[README.md:1](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/README.md#L1-L21) [LICENSE](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/LICENSE) [LICENSE](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/blob/80e85248c65c1ae231e2cf8bbfe0918b7af45c98/benchmark/models/train_code/megatron/LICENSE) [MLSys 2025 论文](https://proceedings.mlsys.org/paper_files/paper/2025/file/270339c997293ca2988c62f4308e389f-Paper-Conference.pdf)
