# HERA H2.5 训练矩阵

## 模型、数据和训练语义

ResNet18 和 MobileNetV2 均采用 torchvision 模型，随机初始化，分类头为 CIFAR-10 的 10 类。ResNet18 使用 3×3、stride 1 的 CIFAR stem 并移除 stem maxpool；MobileNetV2 使用 stride 1 的第一层，分类 dropout 设为 0。每个配置执行真实 forward、cross entropy、backward 和带 momentum 的 SGD。BatchNorm 的运行统计固定，仿射参数仍会更新。这样 microbatch 变化时，不会通过不同的样本分组更新统计或改变 dropout 序列。CUDA 数值舍入仍可能随算子形状改变。全局 batch 的样本顺序、迭代步数和重复种子保持对齐。

CIFAR-10 使用原始二进制 train archive 的第一个成员 `data_batch_1.bin`，总 10,000 条，按原记录顺序从头取训练所需样本。归档 MD5 为 `c32a1d4ab5d03f1284b67883e8d87530`，本地保留 archive 与训练成员两级 SHA-256 和来源元数据。Tiny Transformer 使用可复现的整数 token 规则，32 token、128 词表、64 维、两层、四头因果掩码和真实 next-token 训练；它和 CNN 的输入及性能画像分别归档。 [CIFAR-10 官方说明](https://www.cs.toronto.edu/~kriz/cifar.html) · [本次数据摘要](../../../../experiments/hera/h2_5/results/dataset.json)

## CNN 配置

同一模型内以对应的 `*-base` 为对照，每次改变一个配置字段。默认 global batch 32、microbatch 16、累积两次、workers 0、pageable 输入、Windows job CPU hard cap 40%、job committed memory 4 GiB。两条最小测试使用 global batch 8、microbatch 4、allocator guard 1 GiB。正式配置使用 1.5 GiB PyTorch allocator guard。每个正式单跑配置预热三步，测十步，三次进程级重复。

| 后缀 | 改变项 |
| --- | --- |
| `base` | 对照 |
| `micro8` | microbatch 8、累积四次，global batch 仍为 32 |
| `worker1` | 一个 DataLoader 子进程 |
| `pinned` | pinned 输入和异步 H2D |
| `cpu10` | Windows job CPU hard cap 10% |
| `ram3g` | job commit cap 3 GiB |

两个 CNN 先经过小步实机检查才展开正式矩阵。共置用 `resnet-worker1` 和 `mobile-micro8` 的匹配重复，两个进程显式绑定同一设备和四个逻辑 CPU，在预热后同步开始稳态。父 Job 配置共同 5 GiB commit 容量，子 Job 同时保留各自的限额。是否出现实际内存压力以父 Job 峰值与运行日志判断。 [冻结 CNN 参数](../../../../experiments/hera/h2_5/matrix.json) · [冻结 Transformer 参数](../../../../experiments/hera/h2_5/transformer.json)

## 独立环境和运行

本次 PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118 用独立 venv，沿用系统现有驱动。CUDA 在 NVIDIA GeForce RTX 3060 Laptop GPU 单卡 6 GiB 上验证；采集不需要 H2.4 的 CuPy 环境。CUDA wheel 由官方索引 SHA-256 校验。 [PyTorch 发行安装表](https://pytorch.org/get-started/previous-versions/)

```powershell
python -m venv .venv-hera-h25
$Py = ".\.venv-hera-h25\Scripts\python.exe"
& $Py -m pip install "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" --index-url https://download.pytorch.org/whl/cu118
& $Py -m pip install "numpy==2.3.4" "psutil==7.1.3" jsonschema
$Archive = "$env:TEMP\cifar-10-binary.tar.gz"
Invoke-WebRequest -Uri "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz" -OutFile $Archive
$Data = "$env:TEMP\hera-h25-cifar"
& $Py -B -X utf8 -m experiments.hera.h2_5.workloads --archive $Archive --out $Data --source-url "https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-binary.tar.gz"
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --data $Data --out results-local/h25-smoke --mode smoke --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --data $Data --out results-local/h25-resnet --mode solo --only resnet --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --data $Data --out results-local/h25-mobile --mode solo --only mobile --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --data $Data --out results-local/h25-cohost --mode concurrent --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --matrix experiments/hera/h2_5/transformer.json --out results-local/h25-transformer-smoke --mode smoke --host-label lab-gpu
& $Py -B -X utf8 -m experiments.hera.h2_5.collect --matrix experiments/hera/h2_5/transformer.json --out results-local/h25-transformer --mode solo --only transformer --host-label lab-gpu
```

采集器在已有输出路径存在画像或日志时停止。所有原始观测与失败事件使用独立输出目录保留，部分结果不会用后来的观测覆盖。

共享内存压力对照在 [独立配置](../../../../experiments/hera/h2_5/cohost_ram_probe.json) 中，复用共置命令并传入该配置。该档中实测返回了失败状态；采集器应保留日志，不重试至得到成功时延。