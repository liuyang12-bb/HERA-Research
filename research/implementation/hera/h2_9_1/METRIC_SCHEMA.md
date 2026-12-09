# Metric schema and comparability

| Metric | Unit and denominator |
| --- | --- |
| Mean JCT and P50/P95/P99 JCT | Simulated seconds from submission to native completion. The full set must complete. Percentiles use the nearest-rank order statistic. |
| Mean waiting time | Simulated seconds from submission to first nonempty allocation. Derived over the complete submitted set. |
| Makespan | Last completion minus first arrival, in simulated seconds, once the full set completes. |
| Completed jobs and admission rate | Count of native terminal completions and count of first allocations divided by number of submissions. |
| GPU reservation | Simulated GPU-time fraction. Arena/Sia integrate allocations across native rounds, Gavel sums native worker micro-task GPU-time and HERA integrates H2.8 active lease occupancy. |
| CPU and RAM reservation | HERA reports reserved millicore-seconds and host-byte-seconds over available capacity-time. Other adapters report UNKNOWN. |
| Scheduler wall and CPU time | Host nanoseconds over instrumented native schedule calls. CPU time is the replay process CPU clock. Scope differs and the times do not advance simulated time. |

Arena reports native iteration seconds and aggregate samples/s after reconfiguration overhead. Sia reports native statistical progress units/s from each interval's progress delta, plus native placement, batch, restart and migration records. Gavel records matrix throughput in training steps/s and ideal time fractions versus actual worker assignments. The fairness policy name is available but achieved fairness is UNKNOWN. HERA records reservation ratios, native ranking/search audit and the evaluated marginal share of the forecast pool newly blocked by a candidate. If H2.8 exhausts its probe alternatives, the raw share is null and its existing conservative score penalty is recorded.

`MEASURED` refers to host timing from the CPU execution of the simulator. `PUBLIC_PROFILE` identifies the source artifact, including any values already modeled by that system. `SIMULATED` describes the time axis and resource outcomes. `SYNTHETIC_FIXTURE` marks user-defined quantities and common performance inputs. `UNKNOWN` represents missing or unsupported evidence. No replay metric establishes a training measurement.
