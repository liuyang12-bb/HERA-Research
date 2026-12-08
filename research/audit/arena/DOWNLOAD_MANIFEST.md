# Arena 官方下载清单

| 项目 | 记录 |
| --- | --- |
| 官方仓库 | https://github.com/sjtu-epcc/arena.git |
| 分支 | `ae-eurosys` |
| Commit SHA | `87b09e9109158e351803a940ef089b75d581485a` |
| 提交时间 | 2026-03-05 11:44:22 +08:00 |
| 克隆完成时间 | 2026-12-08 02:33:23 UTC−05:00 |
| 下载命令 | `git clone --recursive -b ae-eurosys https://github.com/sjtu-epcc/arena.git upstream/arena` |
| 克隆退出码 | 0 |
| 工作区状态 | `## ae-eurosys...origin/ae-eurosys`，无文件变更 |
| Origin | `https://github.com/sjtu-epcc/arena.git`（fetch 与 push） |
| 许可证 | Apache License 2.0（见 `UPSTREAM_LICENSE.txt`） |
| Artifact 标识 | Zenodo 18870526，版本 0.0-dev |

`git ls-tree -r HEAD` 找到一个 gitlink，`traces/elasticflow-traces` 固定在 `277ed24d0e908c31a1c98145819e2e3853d8ac00`。该路径在当前提交的 `.gitmodules` 中没有 URL。文件中登记的 `runtime/external/cupti_profiler` 和 `runtime/external/habitat-cu116` 路径均无对应 gitlink。首次递归初始化及递归状态检查均以 128 退出。重试初始化返回 0，但仍未检出该 gitlink，递归状态检查继续报告缺少映射。交付中标记子模块不完整。Philly 仿真读取仓库独立跟踪的 CSV。

原样保存的 README 和 LICENSE 分别为 `UPSTREAM_README.md` 与 `UPSTREAM_LICENSE.txt`。本地克隆、子模块命令和校验输出分别保存在 `git-clone.log`、`git-submodule-update.log`、`git-verification.log`。

[固定提交](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) · [官方 Artifact](https://zenodo.org/records/18870526)
