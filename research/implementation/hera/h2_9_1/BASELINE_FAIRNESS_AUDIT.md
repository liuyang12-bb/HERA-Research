# Baseline fairness audit

| Mechanism | Arena native | Sia native | Gavel native and common | HERA common |
| --- | --- | --- | --- | --- |
| Policy executed | Official Crius with AP | Official adaptive Sia MILP | Official throughput-aware max-min fairness | H2.8 ScalableScheduler with indexed hard gate |
| Work representation | Arena native BERT iterations | CIFAR-10 validation with adaptive batch and convergence/epochs | Fixed step counts with throughput matrix | Fixed optimizer steps with plan-bound time |
| GPU and placement | GPU SKU, elastic count, concrete node/GPU placements | SKU class, elastic replicas and per-node counts | GPU SKU and server/worker assignments, fixed single-GPU count in this fixture | GPU SKU, plan and initial concrete placement, fixed single-GPU common plan |
| Non-GPU hard gate | Unavailable in this simulator path | Unavailable in this simulator path | GPU slots only | CPU/RAM/VRAM ledger gate. No required NUMA/network/PCIe links in this fixture. |
| Reconfiguration and temporal rules | 300-second rounds, native migration and elastic plans | 60-second rounds, native restart and rescale behavior | 60-second dispatch quantum and independently timed native micro-tasks | Event-driven job departures and arrivals, initial plans only |
| Adapter compatibility | Inventory injection and observation hook | Native-name mapping, two-GPU shape table, compatibility calls | Native policy/throughput input and observation hooks | Synthetic plan binding and observation of demand cost |
| Common-mode validity | No exact common-profile projection | No fixed-step common-profile projection | Synthetic common work and performance | Synthetic common work and performance |

Arrival sequence, logical job IDs, node count, GPU SKU class and eight GPU slots match. Exact remaining optimizer-step semantics and the same synthetic performance rows match for Gavel/HERA common mode. Arena and Gavel native accept identical numeric work counts, while the models and profile-step meanings differ. Sia uses a statistically guided stopping rule. Do not rank the three native JCT rows against each other, pool them with common-mode rows, or equate Sia Goodput with Arena samples/s.

The HERA host limits are deliberately slack for the common plan. At full use of a two-card node, the plans use up to 4,000 of 8,000 millicores and 8 of 32 GiB host RAM. Gavel's lack of host enforcement therefore excludes a mechanism comparison under tight resources here. The adapter logs further verify the same inputs, native resource release, and repeatable results. Timing is measured around different calls and compared descriptively only. HERA keeps its original ranking weights and deterministic search count limits. Only its two wall-clock budget settings are disabled in this fixture to avoid a CPU speed dependent search cutoff.
