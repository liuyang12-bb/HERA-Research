# Baseline version manifest

H2.9.1 starts at HERA H2.8 commit [20182926fc0080b5f4e4a2909ba91746313754b4](https://github.com/liuyang12-bb/HERA-Research/commit/20182926fc0080b5f4e4a2909ba91746313754b4). The project tracks the four upstream repositories as Git submodules. The SHA in each Git link determines the source checked out for the replay.

| System | Checkout | Pinned source | License at the pin |
| --- | --- | --- | --- |
| Arena (Crius) | `upstream/arena` | [87b09e9109158e351803a940ef089b75d581485a](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) | Apache-2.0, root `LICENSE` |
| Rubick | `upstream/rubick` | [80e85248c65c1ae231e2cf8bbfe0918b7af45c98](https://github.com/AlibabaPAI/reconfigurable-dl-scheduler/tree/80e85248c65c1ae231e2cf8bbfe0918b7af45c98) | Apache-2.0, root `LICENSE` |
| Sia | `upstream/sia` | [aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70](https://github.com/siasosp23/artifacts/tree/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70) | Root and `sia-simulator/` license **UNKNOWN** at this pin. License files under two bundled AdaptDL benchmark models apply there. |
| Gavel | `upstream/gavel` | [c4fa40097339e9608ab71fd64c8bdea96a5e4a4c](https://github.com/stanford-futuredata/gavel/tree/c4fa40097339e9608ab71fd64c8bdea96a5e4a4c) | MIT, root `LICENSE` |

GitHub resolves Sia and Gavel sources from their official repositories via the Git links. Rubick and Synergy are out of scope for this first adapter pass. Gavel generates RPC stubs into a temporary directory so its simulator imports resolve. The replay runs entirely in simulation mode.

The verified environment used Windows, Python 3.13 and CPU-only inputs. Sia uses the CBC solver via CyLP and Gavel uses CLARABEL for its native CVXPY policy. The [direct dependency pins](../../../../benchmark/requirements-win-py313.txt) capture the tested versions. Sia's upstream guide describes Python 3.10 with NumPy 1.23. This integration handles its removed `np.int` and DataFrame-to-DataFrame `append` calls in the isolated worker. The `audioop-lts` dependency restores a standard-library API imported by Sia's bundled Gavel support on 3.13. [Sia simulator setup](https://github.com/siasosp23/artifacts/blob/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70/sia-simulator/README.md)
