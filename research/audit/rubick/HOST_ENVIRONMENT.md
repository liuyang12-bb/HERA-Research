# Rubick CPU-only 环境

| 项目 | 实际配置 |
| --- | --- |
| 系统 | Windows x64 |
| Python | CPython 3.13.9，Rubick 独立 venv |
| 位置 | 项目 `environment/rubick/.venv` |
| 锁定库 | numpy 2.3.4，scipy 1.16.3，pandas 2.3.3，autograd 1.8.0，加各自的锁定依赖 |
| 依赖核验 | `python -m pip check` 成功。`build_model` 验证 `CUDA_ENV=False`。 |
| GPU 项 | 此次复跑使用 CPU-only 路径。CUDA、CUDA Toolkit、PyTorch/DeepSpeed GPU 依赖未安装到该环境。 |

Python 不等同于原 Docker pin。源码通过公开历史系数完成小规模预测，并使用原 `Application` 查询轨迹，不运行 GPU、Profiler、K8s Scheduler 或大规模模拟。CPU 要求以已验证依赖与接口为边界。[CPU 查询复现](EXPERIMENT_REPRODUCIBILITY.md) · [锁文件](../../../environment/rubick/requirements-cpu.txt)
