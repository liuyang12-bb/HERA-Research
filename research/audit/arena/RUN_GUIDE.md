# Arena CPU-only 复现指南

## 获取源码

```powershell
git clone https://github.com/liuyang12-bb/HERA-Research.git
Set-Location -LiteralPath 'HERA-Research'
git submodule update --init -- upstream/arena
```

## 使用已建立的环境

在 PowerShell 中进入项目根目录，显式调用项目内的 Python。结果目录每次使用新名称。首次克隆后请先按下一节重建环境。

```powershell
if (-not $env:MAMBA_ROOT_PREFIX) { $env:MAMBA_ROOT_PREFIX = Join-Path $PWD 'environment\arena\mamba-root' }
$arenaPrefix = Join-Path $env:MAMBA_ROOT_PREFIX 'envs\hera-arena-sim'
$arenaPython = Join-Path $arenaPrefix 'python.exe'
$env:Path = (Join-Path $arenaPrefix 'Library\bin') + ';' + $env:Path
& $arenaPython -I -B -X utf8 scripts\profile_inventory.py
& $arenaPython -I -B -X utf8 -u scripts\run_smoke.py --output experiments\smoke\replay
```

`-I -B` 隔离用户 Python 配置并关闭上游源码目录中的字节码写入。仿真进程使用 CPU 求解器并通过 `MPLBACKEND=Agg` 关闭交互式绘图。运行脚本会清理继承的 `CRIUS_*` 仿真开关，固定 BLAS 线程，并在加载 pickle 前核对固定 SHA-256。

## 重建环境

跨同类 Windows x64 主机优先使用精确的 Conda 包锁和 pip 版本锁。先按文末官方文档安装 Windows 版 Micromamba，并确认当前终端能运行 micromamba。以下命令使用新的本地根目录，测试重建时可保留当前环境。

```powershell
$arenaMamba = (Get-Command micromamba -ErrorAction Stop).Source
$env:MAMBA_ROOT_PREFIX = Join-Path (Get-Location) 'environment\arena\rebuild-root'
& $arenaMamba --no-rc create --yes -n hera-arena-sim -f environment\arena\conda-lock-win-64.txt
if ($LASTEXITCODE -ne 0) { throw 'Conda rebuild failed' }
$arenaPrefix = Join-Path $env:MAMBA_ROOT_PREFIX 'envs\hera-arena-sim'
$arenaPython = Join-Path $arenaPrefix 'python.exe'
$env:Path = (Join-Path $arenaPrefix 'Library\bin') + ';' + $env:Path
& $arenaPython -I -B -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r environment\arena\requirements-sim.txt
if ($LASTEXITCODE -ne 0) { throw 'pip rebuild failed' }
& $arenaPython -I -B -m pip --isolated check
```

`environment/arena/environment.yml` 提供可由现代 Conda 重建的项目规格。Windows 包构建号以 `conda-lock-win-64.txt` 为准。

## 运行记录

`smoke-config.json` 记录原始 trace、筛选规则、源行号与原值、集群和共享参数。每个策略目录保留 `command.txt`、`config.json`、`stdout.log`、`stderr.log`、`resource-allocation.log`、`metrics.json` 及上游产生的 `results/`。入口脚本直接实例化官方 `Simulator`，只指定输入目录和运行参数。

JCT 为模拟秒，以原版 JCT 数组的长度作为已完成作业数。平均吞吐为固定观测窗口全部调度轮的集群 samples/s 均值，包含空闲轮。Wall time 使用外部进程计时。各项指标用于检查输入、求解、分配和完成路径。

[Micromamba 安装文档](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
