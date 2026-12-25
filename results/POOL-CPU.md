# Two-host CPU scaling check · 26 December 2026

The hypothesis was that parallel execution would increase synthetic throughput with exact
ordered parity. Use the same 4,096 synthetic items, 30,000 rounds each,
without OCR data. Stop on mismatch, 20% I/O wait, throughput loss or
less than 5% gain. [Reproduction](../docs/OFFLINE-JOBS.md#two-host-synthetic-cpu-check)

| Workers | Split | Items/s | Host p95 ms | Parity |
|---:|---|---:|---|---|
| 1 | 1 / 0 | 100.45 | 11.81 | control |
| 16 | 10 / 6 | 1,246.41 | 12.27 / 9.93 | exact |
| 32 | 20 / 12 | 2,136.42 | 12.98 / 10.90 | exact |
| 64 | 40 / 24 | 2,604.67 | 24.97 / 21.09 | exact |

All shards finished on the first attempt. Maximum single-process RSS
was 19.5 MiB and host I/O wait stayed below 0.02%. The last doubling
added 22% throughput and nearly doubled both p95 values. Keep 32 as
the next representative trial size. This one short CPU-only sweep
cannot establish OCR page throughput, shared workload impact, aggregate
memory demand or a production worker limit. No live worker count changed.
