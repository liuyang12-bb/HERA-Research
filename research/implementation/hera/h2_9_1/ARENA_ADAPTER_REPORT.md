# Arena adapter

The [adapter](../../../../adapters/arena.py) uses the official `Simulator`, `Job`, `ResourceQuota`, GPU and node classes and the original Crius `Scheduler.schedule()`. It enables native Alpa/AP and optimal profile queries. The shared trace replaces the simulator's built-in arrival workload and uses native job objects so the stock trace importer does not rescale the explicit remaining iteration counts. The shared inventory changes the V100 node capacity to two for that isolated process.

Arena treats submit time zero as missing and would use host wall time. The adapter adds one second to the entire native timeline including deadlines and returns times relative to that origin. It checks the native completion JCT against its completion events each round.

The worker checks the initial native profile with the official scheduler query, then lets Arena make placement and elastic allocation decisions. Each round reports the native GPU owners, first allocation, actual native completion event, iteration time, aggregate samples/s, reconfiguration count and inferred GPU count or node-set changes. The raw upstream log contains the internal migration/upgrade sequence, including intermediate decisions inside one round. First allocation and completion follow Arena's 300-second simulator clock. [Native round records](results/primary/arena-native.json) · [Native log](results/primary/arena-native.log)

A separate smoke ran two native rounds with one BERT job and the official stock cluster constructor, AP and database. The native optimization assigned an eight-A100 cross-node placement and the job completed in the second round. This smoke checks the unmodified stock constructor and native scheduling path. [Stock result](results/primary/arena-stock.json) · [Stock log](results/primary/arena-stock.log)

Native Arena plans use database locality and parallel configurations. CPU quota, host RAM, HERA's plan identity and a faithful common-profile adapter are unavailable in this integration. [Pinned native simulator](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/simulator.py)
