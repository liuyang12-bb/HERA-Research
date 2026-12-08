# CPU-only 测试报告

在 Windows CPython 3.13.9 环境执行，使用标准库 `unittest`，最终 **51 项测试全部通过**。两个公开画像查询的完整 JSON 输出逐字节复现。[画像运行结果](../../../../experiments/hera/h2_1/profile_replay.json)

```powershell
python -B -X utf8 -m unittest discover -s tests/hera -v
python -B -X utf8 -m experiments.hera.h2_1.profile_replay
```

| 验收项 | 可复查覆盖 |
| --- | --- |
| 1. GPU 足够、CPU 不足 | 单节点 CPU over-cap 返回 FAIL |
| 2. GPU 足够、RAM 不足 | Host RAM 上界超节点内存返回 FAIL |
| 3. CPU 足够、RAM 不足 | 同次报告 CPU PASS、RAM FAIL |
| 4. GPU 型号不符 | 物理 inventory SKU 与口径不匹配 |
| 5. GPU ID 重复 | 单一 placement 复用同卡与不同 owner 争抢同卡均拒绝 |
| 6. CPU 重复 | 重复 requirement ID 与两张卡累计超同一 CPU pool 均拒绝 |
| 7. RAM 重复 | 重复 requirement ID 与不同租约累计超同一主机 RAM 均拒绝 |
| 8. 带宽超额 | 单 job 大于容量和共享链路预留相加超容量 |
| 9. UNKNOWN | 缺需求、容量证明、NUMA、量纲或硬链路。INTERPOLATED 无法下发 |
| 10. 预留成功 | CPU、主机 RAM、具体 GPU/VRAM 与链路一起占用 |
| 11. 部分失败回滚 | 在待发布快照中观察所有 claims 后注入异常，原快照、原租约、所有域用量保持一致。单测也覆盖显式 rollback |
| 12. 提交后释放 | 按正确 owner 释放全部资源并产生终态 |
| 13. 重复释放 | 重复请求报错，generation 与占用保持一致；已释放 owner ID 不能复用 |
| 14. generation 冲突 | 过期请求拒绝；两线程竞争同代，只有一次预留生效 |
| 15. 多节点逐域核算 | 全局 CPU 有余但某节点不足时 FAIL；成功 gang reservation 同时占用并释放两节点 |

额外覆盖包括 certified upper/lower 与观测值分歧、所有权、幂等提交、终态不可重新提交、作用域归集、不同 plan/placement 的绑定拒绝、混合 SKU、Offload PCIe 和固定 profile 摘要的校验。资源测试中的 CPU/RAM/VRAM 和 bytes/s 数值是显式的内存单测 fixture；实验产物保存的是公开读数。[账本测试](../../../../tests/hera/test_ledger.py) · [Profile 测试](../../../../tests/hera/test_profiles.py)
