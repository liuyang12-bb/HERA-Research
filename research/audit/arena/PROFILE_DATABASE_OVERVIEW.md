# 官方性能画像概览

`upstream/arena/database/prof_database.pkl` 为固定提交 `87b09e9109158e351803a940ef089b75d581485a` 中跟踪的 9,417 字节文件，SHA-256 为 `1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88`。在项目隔离 Python 环境中先核对哈希，再扫描 pickle protocol 4 的指令。其指令集合只构造内置字典、字符串和浮点数。统计脚本使用禁止全局对象解析和持久 ID 的 Unpickler 成功加载。从原版仿真入口再次读取时使用同一份文件。

| 维度 | 记录 |
| --- | --- |
| 顶层 | Python `dict`，唯一分区 `optimal` |
| 模型 | BERT、MoE、Wide ResNet 三个家族，16 种模型规模 |
| 模型与 batch 键 | 46 项，其中 3 项无设备记录 |
| 设备画像记录 | 329 条标量端到端迭代时间 |
| GPU 型号 | A10 54 条，A100 77 条，A40 112 条，V100 86 条 |
| GPU 数量 | 1 卡 19 条，2 卡 70 条，4 卡 101 条，8 卡 80 条，16 卡 59 条 |
| Global batch size | 128 有 37 条，256 有 143 条，512 有 101 条，1024 有 48 条 |
| 并行策略 | 该文件只有 `optimal` 粒度，含 0 个显式 PP/DP/MP 元组 |

`database/gen_prof_database.py` 描述了可以包含 `all` 分区的通用格式，格式定义和此次实际文件的覆盖范围分别记录。当前的 `optimal[模型_规模_batch][设备键]` 是端到端单次迭代用时；原版 `DatabaseQuerier.query_db()` 用 batch size 除以用时计算吞吐。基线的 `only_dp` 分支在缺少 `all` 时按原版逻辑读取 `optimal`，并以独立的 `database/dp_mem.json` 做 DP 显存可行性检查。生成或推断具体并行度需要另外的输入记录。

`db_querier.py` 把 `dp_mem.json` 的值与每卡 `GPUSpec.max_mem` 比较，二者属于 GPU 显存。硬件目录另有 `max_bw` 字段，当前 pickle 及此查询路径没有提供其链路测量或单位定义。当前 pickle 不含主机 RAM、CPU 核数、PCIe 链路带宽或网络带宽字段。设备键中的 host 数表示放置拓扑。

完整的 GPU/节点分布、模型规模和指令计数见 `profile_inventory.json`，本地加载日志为 `profile-load.log`，统计命令见 `RUN_GUIDE.md`。
