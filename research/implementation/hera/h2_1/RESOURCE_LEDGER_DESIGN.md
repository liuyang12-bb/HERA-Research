# 逐节点资源账本与原子语义

`ResourceSnapshot` 冻结了节点和带宽库存、拓扑 revision、generation 与租约历史。有效用量为 RESERVED 和 COMMITTED 租约的逐域非负整数和。具体 GPU slot 和 VRAM 以 node/GPU ID 记账，CPU 与 RAM 分别在 node 及指定 NUMA pool 记账，bytes/s 以共享域 link ID 聚合。`gpu_owner(gpu_id)` 检索当前 owner，`usage()` 返回各域用量副本。

## 检查顺序

1. 核对 workload、PlanID、placement ID、requirement revision 和拓扑。核对 GPU SKU、物理卡与 node 映射、唯一 rank/GPU ID、每 role 的卡数。一个 owner 同时最多有一个活跃 lease。
2. 将需求作用域展开。JOB 落到明确 coordinator，RANK 与 GPU 通过具体映射确定节点，NODE 直接落在指定节点。每个已放置节点需要 CPU 和 peak RAM 条目，每个请求的 GPU 需要 VRAM 条目。不同组件可加总，重复 requirement ID 报错。跨节点没有用一个全局总量替代局部容量。
3. 检查 CPU/RAM 父级和 NUMA 子级。已管理 NUMA 域下的正需求需有明确 pool，显存和 Host RAM 单位独立。`numa_domains=()` 声明节点可作为单个 quota pool，`None` 代表未知。所需局部位置信息不明就 UNKNOWN。
4. 按关联链路的类别、节点成员和确切 ID 检查每个共享带宽池。Host Offload 要求各 GPU 的 PCIe root 有相应需求。没有带宽包络或者用量缺上界时为 UNKNOWN。
5. 已认证 demand upper 与 capacity lower 按单位比较，`available=capacity_lower−active_usage`，保留实际差值。任何已知冲突或超限使整体 FAIL，其次是 UNKNOWN，全部满足才 PASS。输出 `ConstraintCheck(status,code,subject,reason,requested,available)`。

## 单进程事务

| 操作 | 条件 | 可见状态 |
| --- | --- | --- |
| `reserve(candidate, expected_generation)` | 锁内核对最新 generation，再检查候选。准备完整 GPU/VRAM、CPU、Host RAM 和带宽 claims，校验拟发布快照 | 所有 claims 一起计入 RESERVED，generation 加一。预检查失败或较晚的校验异常保留既有快照 |
| `commit(lease_id)` | 只提交活跃的 RESERVED hold。其它 owner 的操作无法使用已经预留的资源 | 一次转为 COMMITTED。重复 commit 返回原收据，generation 与占用不变 |
| `rollback(lease_id)` | 对 RESERVED lease 全量撤销。已回滚的 lease 可幂等重试 | 转为 ROLLED_BACK，资源恢复。已经提交的 lease 走 owner release |
| `release(owner_id)` | 必须存在该 owner 的 COMMITTED lease | 转为 RELEASED，一次清除占用。重复释放、未知 owner、只预留未提交的 owner 均被拒绝 |

发布前复核 active owner 唯一、GPU slot 和显存绑定、NUMA 子级与节点用量一致、每资源域不超额。所有修改由同一把锁与一次 snapshot 替换生效。拒绝、成功及幂等重试都记录单调事件序号、操作、owner、lease、前后代数、结果、原因及可行性检查明细。失败不消耗 generation。

释放后的 owner ID 作为终态保留。因为 `release` 接收的是 owner 而非 lease token，该 owner 不能再用于新作业，可防止旧 release 重试误释放新分配。撤销未提交的 lease 后允许同一 owner 创建新尝试。提交使用仍活跃的持有凭证，预留以后其它作业改变 generation 不使该凭证失效。

[实现](../../../../hera/ledger/ledger.py) · [容量与快照](../../../../hera/resources/inventory.py) · [并发及迟发故障测试](../../../../tests/hera/test_ledger.py)
