# Arena 画像数据流

从源码可见两条可汇总的画像生产线和一条用于 tuner 的旁路。公开仿真库的 optimal 与已发布最优 aggregate 的键规范化结果完全相同。估计 aggregate 单独保存，不在当前仿真库的根键中。[两条归并命令 · runtime/jaxpr/prof_log/parse_raw_data.py:90–110](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/prof_log/parse_raw_data.py#L90-L110) · [规范化与加载入口 · database/gen_prof_database.py:49–143](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L49-L143) · [只读对比证据](profile_evidence.json)

~~~mermaid
flowchart TD
    J["模型 JAXPR / 层负载 / 输入设备配置"] --> P["Cell 与 PipelinePlanner"]
    P --> T["tuning 库: plan_set 与 selected stage count"]
    P --> H["编译并提取 Stage HLO"]
    H --> O["单卡算子耗时 + 离线通信表"]
    O --> C["Cell 端到端估计与并行度五元组"]
    C --> E["estimate_all aggregate"]
    M["Alpa 搜索 / 实际运行"] --> U["设备键对应单一迭代秒数"]
    U --> V["optimal aggregate"]
    E -. "生成器为 all 预留；此次发布没有 all" .-> B["prof_database.pkl"]
    V -->|"键规范化后一致"| B
    B --> Q["DatabaseQuerier"]
    DP["独立 DP GPU 显存表"] --> Q
    Q --> S["Scheduler: 可行、吞吐、可选明细"]
~~~

| 节点／调用者 | 输入 | 输出与状态 |
| --- | --- | --- |
| load_model_and_generate_sharded_hlo ← estimate_one_cell | JAXPR、Cell、物理 mesh 和 stage logical shapes | 编译并保存 sharded HLO、优化 HLO、跨 stage 变量信息；可选写 tuning plan_set。planner 的层负载计算是早期估计输入。[准备、编译、保存 · runtime/jaxpr/runtime_profiler.py:744–890](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L744-L890) · [层负载到分区 · runtime/pipeline/planner.py:661–713](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/pipeline/planner.py#L661-L713) |
| parse_hlo_and_profile_xla_ops ← estimate_one_cell | 已编译 HLO、设备型号、stage shapes、warmup、单卡后端、离线通信数据 | GPU 内存足迹筛选，分拆算子/通信与各向 stage 时间。编译/计时支持 CUPTI 分支，失败可返回空值。[GPU 足迹与解析入口 · runtime/jaxpr/runtime_profiler.py:1001–1088](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1001-L1088) · [显存检查 · runtime/jaxpr/runtime_profiler.py:1210–1246](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1210-L1246) · [GPU 算子编译与计时 · runtime/jaxpr/hlo_profiler.py:1072–1204](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/hlo_profiler.py#L1072-L1204) |
| constr_e2e_pipeline_iter_time → _gpipe_e2e_pipeline | forward/backward/apply-grad 计时和 microbatch | 以 GPipe 模型计算计算、stage 内、stage 间及总迭代时间，写回 Cell.perf_lookup_table。estimated runner 用平行度五元组记录，失败时也可能留下整数 −1。[流水线估计 · runtime/jaxpr/runtime_profiler.py:1560–1717](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1560-L1717) · [Cell 性能更新 · runtime/jaxpr/runtime_profiler.py:1972–2015](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1972-L2015) · [五元组输出 · runtime/jaxpr/crius_uniform_profile.py:127–171](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/crius_uniform_profile.py#L127-L171) |
| runtime_profiler.main → optimize_thr_with_alpa_enabled／measure_thr_with_alpa_enabled | GPU 资源、模型、搜索或已经给定的并行度 | 搜索路径的正值只保存一个浮点迭代秒数；给定并行度的测量路径保存 (并行度, 秒数)。此类 ground_truth 不是本次调度所读取的全部画像。[两个 GPU 分支 · runtime/jaxpr/runtime_profiler.py:1723–1837](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1723-L1837) · [输出目录与键 · runtime/jaxpr/runtime_profiler.py:2330–2364](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2330-L2364) · [输出格式 · runtime/jaxpr/runtime_profiler.py:2434–2459](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L2434-L2459) |
| parse_raw_data.merge → gen_prof_database 预期路径 | 按模型的原始数据与设备子键 | merge 同模型的各类设备，拒绝重复子键；生成器规范化 wide_resnet 等模型键以及 hosts/devices。opt 路保留 float，est 路计划写 [model][device][parallel_degree]。发布分支各函数有显式调试 exit，不能视为已跑通的生产再生成命令。[归并 · runtime/jaxpr/prof_log/parse_raw_data.py:23–53](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/prof_log/parse_raw_data.py#L23-L53) · [两类规范化及提前退出 · database/gen_prof_database.py:49–122](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L49-L122) · [目标文件写出 · database/gen_prof_database.py:125–143](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/database/gen_prof_database.py#L125-L143) |
| DatabaseQuerier → Scheduler | 下载中固定的 9,417 字节标量库、dp_mem.json、QueryConfigs | 返回 feasible、吞吐、可选明细；tuning_database 不经此接口。[输入／输出 · db_querier.py:55–99](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L55-L99) · [消费逻辑 · db_querier.py:208–351](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/db_querier.py#L208-L351) |

相等性检验仅复制键的转换语义，读取三份固定 SHA-256、纯数据 opcode 的工件。未执行会写上游库的生成器。因此已证实数据关系，原作者生成该快照的历史命令为 UNKNOWN。审计脚本位于 scripts/phase_a0_1/inspect_profiles.py。
