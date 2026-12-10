| System | Load (s) | p50 per message (ms) | p95 (ms) | p99 (ms) | Throughput (messages/s, batch) |
|---|---|---|---|---|---|
| keyword | 0.00 | 0.01 | 0.02 | 0.04 | 104,006 |
| baseline | 0.88 | 0.43 | 0.65 | 0.75 | 23,560 |
| neural | 0.03 | 0.04 | 0.08 | 0.09 | 47,505 |
| neural_own | 0.00 | 0.08 | 0.12 | 0.14 | 52,446 |

Cold start of `python src/predict.py` (baseline, includes Python and library start-up): 1.1 s. Machine: Linux-6.18.44-fc-v1362-x86_64-with-glibc2.39, 4 CPUs, torch threads 4.
