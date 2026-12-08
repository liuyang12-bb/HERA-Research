# Arena 依赖审计

以固定 commit 的 README、`runtime/profile_cu118.Dockerfile`、`runtime/jaxpr/cpp/install.sh` 和仿真导入路径为准。仓库根目录没有 `requirements.txt`、`environment.yml` 或 `Dockerfile`。检索到的其他 Dockerfile 和 requirements 位于内嵌的 profiler 组件中。根目录 `database/gen_prof_database.py` 是画像生成入口，最小仿真直接读取提交中的数据库。

| 依赖 | 版本或来源 | 所属模块 | CPU-only 需要 |
| --- | --- | --- | --- |
| Python | 环境固定 3.13.9。官方镜像为 3.8 | 全部 Python 入口 | 是 |
| NumPy | 2.5.5。官方镜像固定 1.23.5 | Simulator、调度器、资源和画像查询 | 是 |
| Pandas | 2.3.3。官方未固定 | `utils.read_csv_file` 解析 trace | 是 |
| orjson | 3.13.0。官方未固定 | `utils.read_json_content`，集群和显存表 | 是 |
| CVXPY | 1.9.4。官方未固定 | Sia/Gavel 顶层导入及优化建模 | 是，标准入口会同时导入二者 |
| CVXOPT / GLPK | CVXOPT 1.3.3、GLPK 5.0，conda-forge | Sia 指定 GLPK_MI | 是，运行 Sia |
| IBM CPLEX | 22.2.0.1，PyPI | Gavel 指定 CPLEX | 是，运行 Gavel |
| SciPy | 1.18.1 | CVXPY 和 Statsmodels 的依赖 | 是，传递依赖 |
| Matplotlib / Pylab、Statsmodels | Matplotlib 3.11.2、Statsmodels 0.15.0。官方镜像安装 Statsmodels | 绘图和分析，`simulator.py` 顶层导入 `plot.plotter` | 是，原版入口在无绘图模式也会导入 |
| Flask、deprecated | 官方 Dockerfile 未固定 | Worker 服务，HLO profiler | 否 |
| Alpa、Ray | 官方 Dockerfile 安装 Alpa，README 和源码调用 Ray | 分布式 GPU Runtime 和通信画像 | 否 |
| CUDA / cuDNN、CuPy | `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04`、`cupy-cuda11x` | GPU Runtime 和通信 profiler | 否 |
| JAX / jaxlib | 官方镜像固定 GPU wheel `jaxlib==0.3.22+cuda113.cudnn820` | GPU Runtime、planner、HLO/通信 profiler | 否 |
| CUPTI、CMake、Habitat | CUPTI 来自 CUDA 目录，镜像固定 CMake 3.24.1。安装脚本编译 `crius_cupti` | GPU 内核画像 | 否 |
| NCCL | README 设置 `NCCL_SOCKET_IFNAME`，`runtime/jaxpr/communication.py` 调用 CuPy NCCL 和 Ray collective | GPU 通信画像 | 否 |
| CBC | 官方镜像安装 `coinor-cbc`，Sia 包含可选分支 | 可选 CPU 求解器 | 否，本次用官方默认 GLPK_MI |
| PyTorch | 仿真导入路径未发现 | 无当前入口依赖 | 否 |

Pandas 2.x 用于保持 `utils.py` 中 `data.iloc[_row_idx][i]` 的位置索引行为。选择 Python 3.13.9 是为了使用本机 Windows 上可获得的 CPU 二进制包，并保留官方源码中的导入和仿真调用。Python 3.8 适用于官方 GPU 容器规格。

启动调用关系为 `simulator.py` → `scheduler.py`、`trace_manager.py`、`job/job.py`、`resources/`、`baselines/` 和 `plot/plotter.py`。GPU Runtime、JAX、PyTorch、CUDA、CUPTI、NCCL、Alpa 和 Ray 均不在该启动路径中。`--enable_alpa` 在 `Simulator.__init__` 中设置 `CRIUS_FORCE_DEPLOY_WITH_AP`，供仿真消费已有 AP 画像。

本地环境验证记录包括 `import-check.log`、`pip-check.log`、`simulator-help.log` 和项目环境目录的版本锁。
