# HERA H2.4 真实画像采集

## 实验对象与证据

采集器对真实 MNIST 训练图像执行 CUDA 单设备 softmax 分类，前向、交叉熵梯度与带 momentum 的 SGD 均在 GPU 上运行。每步按 global batch 归一化梯度，microbatch 改变时以梯度累积保持 64 个样本每步。独立 NumPy 检查验证了两次累积对应的一次 CUDA 更新和交叉熵。采用 CuPy 13.6.0、CUDA 11.8、NumPy 2.3.4 和 psutil 7.1.3。CUDA 模块的源代码随仓库发布，数据文件由矩阵中的 SHA-256 检验。 [CuPy 安装文档](https://docs.cupy.dev/en/v13.6.0/install.html) · [MNIST 数据来源](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/image_classification/mnist.py)

主矩阵在 NVIDIA GeForce RTX 3060 Laptop GPU 6 GiB、Windows 11 WDDM、驱动 546.30、16 个逻辑 CPU 上执行。每个配置用三个独立进程重复，每次初始化模型、预热 3 个 optimizer steps、测量 20 步。每个重复块内交替正序和逆序执行单跑配置，随后运行使用相同重复编号和 seed 的两进程并发组合。CUDA 模块编译、数据归档读取和模型初始化在 warmup 计时前完成。并发以预热后的进程屏障同步，记录真实重叠时段和稳态完工墙钟。单设备 WDDM 时间复用的实测属于并发校准，H2.1 的独占 GPU 准入方式没有变化。

| 阶段 | 固定变量 | 变化 |
| --- | --- | --- |
| CPU 压力 | 数据增强负载、同 GPU、batch 64、microbatch 32、2 个 loader workers | Windows Job CPU hard cap 10% / 40%；另有同配额 0 worker 对照 |
| Host RAM | float32 全量 MNIST 主机缓存、同 GPU、batch 64、microbatch 32、CPU hard cap 40% | Windows job commit cap 2 GiB / 4 GiB |
| 计算配置 | 同一 GPU、数据、CPU hard cap 和 global batch | microbatch 32×2 / 16×4；追加预先展开并归一化实际输入的独立计算侧矩阵 |
| H2D 路径 | 相同输入、GPU、batch、CPU hard cap | pageable / pinned 微批传输 |
| 并发 | loader-high 与 compute-micro32 各自的 workload、Plan、GPU 和配额 | 各自单跑与在同一物理设备共同运行 |

统计针对同一配置、同一 binding 的样本，报告逐步的均值、中位数、最近秩 P95、最小和最大，并纳入三重复间波动。三重复的 P95 是最高观测值，无法给出尾部置信区间。首轮现场采集与计算侧补充采用各自的 workload/代码指纹和独立归档。

## 资源字段口径

- Windows Job Object 的 CPU hard cap 以 1/10000 调度周期比例回读。1000 / 4000 记录为原生单位，不能按 worker 或独占核换算。Job accounting 取稳态开始和结束的 CPU 时间差，峰值是采样区间的 CPU 秒 / 墙钟秒。Windows 路径未获得可靠 throttling 事件数或时长，两项均为 UNKNOWN。 [Microsoft CPU rate control](https://learn.microsoft.com/en-us/windows/desktop/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)
- 同时记录主进程 RSS、进程树 RSS 采样峰值和 OS Job committed peak。RSS 树求和可能重复计共享页，commit cap 与 RSS 分列。Windows NUMA 内存分布为 UNKNOWN。Linux 工具支持事先启用了 CPU 与 memory controller 的 cgroup v2 委派目录，读取 `cpu.max`、`cpu.stat`、`memory.max`、`memory.peak` 和 `memory.numa_stat`。本次实测在 Windows 完成。 [Linux cgroup v2 文档](https://docs.kernel.org/admin-guide/cgroup-v2.html)
- VRAM 是 CuPy 内存池的已用及已保留 bytes，在稳态同步点读峰值。NVML 提供整个 GPU 利用率，显示任务或同伴都可能占用；短运行的采样可能只有少数点。每步包括 DataLoader、传输、CUDA 训练和同步，另有 GPU stream 与 H2D CUDA event 区间。 [NVIDIA GPU 利用率字段](https://docs.nvidia.com/deploy/nvidia-smi/index.html)
- 采集已确认显式 pinned 输入的单微批缓冲量。整个进程或运行时的 pinned memory 总量为 UNKNOWN。
- [统一 Schema](profile.schema.json) 区分 `MEASURED_TRAINING`、`PUBLIC_PROFILE` 和 `SYNTHETIC_FIXTURE`。实测记录检查 workload、Plan、GPU、精确物理设备和资源配置绑定，设备使用稳定散列标识。公开投影允许未提供的绑定留空。记录的水位与时延使用观察层级；作为未来硬准入证书前仍需独立验证需求上界和容量下界。

## 复现

从仓库根目录运行。CUDA 11.8 版本的 CuPy 与相应 runtime/NVRTC 只装在隔离环境。

```powershell
python -m venv .venv-hera-gpu
$Py = ".\.venv-hera-gpu\Scripts\python.exe"
& $Py -m pip install "cupy-cuda11x==13.6.0" "nvidia-cuda-runtime-cu11==11.8.89" "nvidia-cuda-nvrtc-cu11==11.8.89" "numpy==2.3.4" "psutil==7.1.3"

$Data = Join-Path $env:TEMP "hera-mnist-train"
New-Item -ItemType Directory -Force -Path $Data | Out-Null
foreach ($File in @("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")) {
    Invoke-WebRequest -Uri "https://storage.googleapis.com/cvdf-datasets/mnist/$File" -OutFile (Join-Path $Data $File)
}
& $Py -B -X utf8 -m experiments.hera.h2_4.calibration.collect --data $Data --out experiments/hera/h2_4/results/calibration-local --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_4.calibration.collect --matrix experiments/hera/h2_4/calibration/compute-focused.json --data $Data --out experiments/hera/h2_4/results/compute-focused-local --host-label lab-gpu
```

Linux 使用匹配的 NVIDIA 驱动和 CUDA runtime，另传 `--cgroup-root` 指向本用户可创建子 cgroup 的专用委派目录。采集失败会保留无结果状态，完整矩阵中出现失败时返回非零；可以将详细诊断输出到本地 `--private-logs` 目录。

[主矩阵](matrix.json) · [计算侧补充矩阵](compute-focused.json) · [主矩阵原始数据](../results/calibration/profiles.jsonl.gz) · [计算侧原始数据](../results/compute-focused/profiles.jsonl.gz)
