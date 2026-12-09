# Small replay report

The fixed fixture contains 12 logical jobs on four two-GPU nodes. The inventory has eight simulated V100 slots. Seed 23 and the full ordered submission envelope are recorded. Nine jobs arrive at 0 s, two at 300 s and one at 600 s. Every reported episode completed the full set, started all 12 jobs and confirmed that all allocations were released. Each case was run twice in fresh processes. Repeated allocations, job timestamps, native outcomes and non-timing metrics matched. The separate Arena stock smoke completed one job in two native rounds with its normal inventory.

## Native profile runs

Each row uses a different original workload projection. The results validate the adapter and the source's own time model.

| Native simulator | Completed | Admission | Mean JCT (s) | P50 / P95 / P99 JCT (s) | Mean wait (s) | Makespan (s) | Native GPU occupancy |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Arena | 12/12 | 100% | 550.00 | 600 / 600 / 600 | 75.00 | 900.00 | 91.67% |
| Sia | 12/12 | 100% | 3,944.33 | 3,621 / 6,501 / 6,501 | 740.00 | 6,801.00 | 78.18% |
| Gavel | 12/12 | 100% | 59.24 | 12.02 / 312.82 / 312.82 | 51.40 | 616.02 | 1.91% |

Each native simulator reports CPU and host RAM reservation as UNKNOWN. Sia stops at the native application completion rule. Arena advances in 300-second intervals including its native completion accounting. Gavel's original V100 matrix drives its micro-task completion times. Their aggregate JCTs are specific to these model/matrix projections.

## Common synthetic optimizer-step profile

| Simulator | Completed | Admission | Mean JCT (s) | P50 / P95 / P99 JCT (s) | Mean wait (s) | Makespan (s) | GPU occupancy | CPU reserved | Host RAM reserved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Gavel | 12/12 | 100% | 254.67 | 244 / 564 / 564 | 55.00 | 928.00 | 31.14% | UNKNOWN | UNKNOWN |
| HERA H2.8 | 12/12 | 100% | 199.33 | 168 / 336 / 336 | 6.67 | 920.00 | 31.41% | 15.71% | 7.85% |

Both rows use the same fixed synthetic counts and 0.25/0.125 optimizer steps/s per one GPU. Under this specific trace, jobs j09 and j10 both first acquired Gavel workers at 600 s after arriving at 300 s. HERA starts both at 300 s. Gavel starts j08 immediately and HERA starts it at 80 s. This exposes different queue, round and dispatch behavior even when the rates agree. The HERA host resource constraints are slack in this fixture, so the result gives no estimate of the effect of CPU/host RAM awareness in a contested cluster. These are simulated outcomes from one fixed workload sequence.

## Runtime observation

The wall and process CPU clocks measure the replay instrumented scheduler calls. The measurement boundary differs by system. Gavel measures its policy and worker assignment phases, Sia wraps `Cluster.optimize_policy`, Arena wraps `Scheduler.schedule`, and HERA wraps its native scheduling call including logging of the opportunity-cost probe. Timing values and units for both repeats are in [the machine-readable summary](results/summary.json) and individual run results. These clocks were kept separate from simulated durations.

| Case | Scheduler wall (ms) | Scheduler process CPU (ms) |
| --- | ---: | ---: |
| arena-native | 31.08 | 31.25 |
| gavel-common | 91.47 | 93.75 |
| gavel-native | 93.15 | 62.50 |
| hera-common | 10.16 | 15.62 |
| sia-native | 3749.86 | 3703.12 |

## Reproduce and inspect

Run with Python 3.13 on Windows from the repository root. The four included simulator workers use CPU only. The H2.8 stress test is opt-in and the following commands keep it disabled.

```powershell
git submodule update --init upstream/arena upstream/sia upstream/gavel
python -m venv "$env:TEMP\hera-h2-9-1"
$python = "$env:TEMP\hera-h2-9-1\Scripts\python.exe"
& $python -m pip install -r benchmark/requirements-win-py313.txt
& $python -B -m benchmark.run --out "$env:TEMP\hera-h2-9-1-replay"
$env:HERA_H28_LARGE_TESTS = '0'
& $python -B -m pytest -q -p no:cacheprovider tests/hera
```

- [Fixed configuration](../../../../benchmark/small.json) and [filled input projection](results/input_projection.json).
- [Primary raw logs and results](results/primary), [independent repeat](results/repeat), [machine-readable summary](results/summary.json) and [CPU-only tests](results/cpu-tests.log) and [file checksums](results/SHA256SUMS).
- [Fairness audit](BASELINE_FAIRNESS_AUDIT.md), [metric semantics](METRIC_SCHEMA.md) and [adapter lifecycle](ADAPTER_ARCHITECTURE.md).
