# Adapter architecture

The benchmark loads one versioned workload envelope, cluster inventory and native mapping configuration. Each execution of `python -m benchmark.run` launches a separate process per case. This prevents Arena, Sia and Gavel from sharing ambiguous module names such as `job`, `utils` and `scheduler`. The child creates its own simulator, policy, time axis and scheduler state. Only the HERA worker imports HERA's candidate templates, indexed ledger and ScalableScheduler.

| Interface | Semantics |
| --- | --- |
| `initialize_cluster(cluster, config, mode)` | Validates mode and homogeneous input shape and stages a fresh episode. |
| `submit_job(job)` | Stages a unique job and validates the source-specific projection. The worker delivers arrivals in simulator order. |
| `schedule()` | Drives one complete bounded episode. The returned result has each submission, native phases/rounds, terminal allocation and metrics. |
| `release_job(job_id)` | Confirms a native completion and that its allocation was released. Repeated acknowledgements and active cancellations return false. |
| `get_allocation()` | Returns the terminal active allocation. Round-level assignments and events are available on the replay result. |
| `get_scheduler_metrics()` | Returns typed metric values and provenance, including UNKNOWN when unsupported. |

Online submission after scheduling begins, active job cancellation, pausing a native replay between calls and live GPU control are outside the episode contract. GPU IDs are native logical simulator devices. Sia exposes per-node replica counts and no individual device IDs. HERA has physical-device-shaped IDs in a synthetic inventory.

The [runner](../../../../benchmark/run.py) archives child stdout and stderr for each attempt, a resolved input projection, a full result per attempt and a hash-indexed summary. A trace hash binds the inputs to each result. The reproducibility check compares allocations, job records and simulator outcomes after removing scheduler and search timing fields. Each complete episode must have one native release acknowledgement per submitted job and an empty terminal allocation.
