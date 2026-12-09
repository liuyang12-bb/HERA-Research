# Workload schema v1

The [workload types](../../../../benchmark/workload/__init__.py) separate the shared envelope from a projection keyed by system and replay mode. The [resolved input](results/input_projection.json) lists both for every job.

| Field | Unit | Source and system support |
| --- | --- | --- |
| Job ID | `id` | Fixed fixture, shared by all workers. Sia's native name is prefixed by the application name and mapped back. |
| Arrival time | `s` | Fixed fixture, shared exactly. Arrivals align with Arena's 300-second rounds. |
| Workload fingerprint and model | `id`, `model` | Source- and batch-specific label for native projections. Common mode has separate synthetic fingerprints with fixed plan references. |
| Batch semantics | `samples/step`, Sia `target samples` | Fixed batch for the other projections. Sia may tune it during native adaptive allocations. |
| Remaining training work | `native iteration`, `training step`, `optimizer step` | Fixed counts for Arena and Gavel, and identical optimizer-step counts in Gavel/HERA common mode. Sia has UNKNOWN fixed remaining steps and uses its native convergence/epoch stopping rule. |
| GPU requirement | `gpu` | Initial minimum hint for native elastic policies, fixed count in Gavel and in common mode. |
| CPU requirement and host RAM | `millicores`, `bytes` | Explicit synthetic per-job claims used by HERA. No verified demand for the native profiles, and unsupported for enforcement by Gavel common. |
| Execution plan | `plan id` | Native execution plans cannot be keyed by HERA Plan ID. Common mode uses one fixed synthetic projection per fingerprint. |
| Performance evidence | `profile key`, `optimizer step/s` | Native systems use their own published artifacts. Common mode uses explicit synthetic rates of 0.25 or 0.125 optimizer steps/s on one V100. |

Each field includes `value`, `unit`, `source`, `evidence_status` and `supported_systems`. `UNKNOWN` is a null value and fails a typed required lookup. Native performance references come from Arena's BERT 760M at batch 128, Sia's Azure CIFAR-10 traces and Gavel's batch-128 ResNet-18/ResNet-50 matrix. Shared IDs and arrivals permit a transport-level comparison. Model, training work and time objectives differ across the original artifacts.
