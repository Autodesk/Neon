# Multi-GPU reduce breakdown (nsys 2024.5.1, N=320 g=8, Overlap=None)

Profile: `cg_reduce_g8_none.nsys-rep` (30 iters, 8 A100s).

## GPU kernel time (whole run)
| Kernel | Avg | Role |
|---|---|---|
| dense_grid_reduce (rTr/pAp map+block) | ~60–64 µs | stage-1 per GPU (parallel) |
| CUB DeviceReduce / SingleTile | ~3–4 µs | stage-1 finalize |
| combine_partials_kernel | **2.2 µs** | stage-2 fold (tiny) |

## Memcpy
| Op | Count | Avg | Notes |
|---|---|---|---|
| Peer-to-Peer (all) | 917 | 8.2 µs | halo planes + stage-2 8-byte copies |
| 8-byte copies | ~480–500 | ~2–5 µs each | stage-2: 8 serial/reduce × 2 reduces/iter |
| D2H | 117 | 2.9 µs | Inline host scalar readback |

## Conclusion
- Stage-1 is healthy (~60 µs wall with 8-way parallelism).
- Stage-2 combine kernel is negligible; the **N serial 8-byte peer copies** plus host drain inflate the profiled reduce phase to ~0.25 ms.
- Fix: one-kernel peer-pointer fold (remove N peer copies); keep fan-in events.
