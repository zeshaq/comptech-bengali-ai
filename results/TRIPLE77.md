# Start decoding each batch as soon as it reaches the CPU

**Throughput rose from 610 to 858 handwritten lines per second**
on a single L40S. Waiting for each batch in order saved a median
333 ms per 702 prepared lines compared with waiting for the entire
GPU pass first. All twelve pairs favored the change. Every FP32 logit,
raw winning path and interpreted result matched the frozen reference
on all 27 passes. Use the overlap path for repeated offline runs of
this workload. Keep the full barrier for reproduction.

## What the clock covers

The [protocol](../finetune/hand_lines/TRIPLE77.md) starts with
ordinary host image tensors and ends after all raw winning IDs are
ready and the device is drained. The same 24 batches, including
three short tails, pass through the three [Both readers](HAND-VARIATION.md)
in seed order. Both arms copy to pinned memory, run six shared
shape-specific graphs on one stream, copy the triples to disjoint
host buffers and record an event per batch. Both use [FP64 probability
mixing](MIXTURE75.md), the same four-thread [bounded search](ENSEMBLE68.md)
and the same four-gram. The overlap arm removes only the initial
device-wide wait before consuming the events.

| Median time per 702 lines | Serial | Overlap |
| --- | ---: | ---: |
| Submit work | 5.04 ms | 5.07 ms |
| Initial barrier | 802.64 ms | <0.01 ms |
| Wait on individual batches | 0.35 ms | 474.64 ms |
| Decode on CPU | 343.31 ms | 338.11 ms |
| Drain | 0.18 ms | 0.13 ms |
| Full measured pass | 1,151.46 ms | 818.52 ms |
| Clear buffers, outside timing | 24.49 ms | 24.46 ms |
| Verify outputs, outside timing | 326.80 ms | 327.39 ms |

These are separate medians of host intervals. Their sum need not equal
the median total. They do not time individual GPU kernels. Reading
files, preparing pages and crops, loading the model, clearing and
checking buffers, rendering text and communicating with a service
are outside the measured path. The 702 lines are previously observed
internal [BN-HTRd training diagnostics](../finetune/hand_lines/DATA.md).
Repeated passes give timing evidence for these inputs only.

## Paired measurements

Serial ran first in odd pairs. The median of unrounded same-pair
ratios was **1.40705×**. It was 1.40753× with serial first and
1.40693× with overlap first. Omitting any one pair gave 1.40698×
to 1.40713×. The result passed the prespecified 1.05×, nine wins
and both-order checks.

| Pair | Serial ms | Overlap ms | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 1,145.55 | 818.36 | 1.39981× |
| 2 | 1,147.86 | 816.50 | 1.40582× |
| 3 | 1,151.25 | 816.98 | 1.40916× |
| 4 | 1,151.44 | 817.58 | 1.40835× |
| 5 | 1,151.49 | 818.41 | 1.40698× |
| 6 | 1,151.90 | 818.62 | 1.40713× |
| 7 | 1,152.55 | 818.53 | 1.40807× |
| 8 | 1,148.81 | 819.20 | 1.40236× |
| 9 | 1,155.69 | 819.37 | 1.41045× |
| 10 | 1,151.43 | 818.51 | 1.40673× |
| 11 | 1,151.66 | 819.73 | 1.40493× |
| 12 | 1,156.38 | 821.41 | 1.40780× |

## Resource cost and verification

The [runner](../finetune/hand_lines/bench_combined77.py) spent
2.257 s loading, 0.699 s constructing and checking the CPU decoder,
0.081 s setting up the queue and 2.171 s capturing graphs. The eager
pass took 1.540 s, followed by graph warmups of 1.156 s and 0.816 s.
The process measured 41.934 s overall inside the harness. It used
PyTorch 2.8.0+cu128, NumPy 2.3.2, FP32 with TF32 off and a single
Torch host thread. The container CPU quota was eight cores on a
shared system.

Each pass staged 23,715,840 input bytes and 244,569,600 output
bytes in pinned host buffers. Both measured arms peaked at 159.18
MiB allocated and 2,250 MiB reserved on the GPU. Including setup
and eager execution, peak allocation reached 732.29 MiB. The
minimum free memory among 58 whole-device observations was
42,241.38 MiB. A sample minimum cannot establish the instantaneous
minimum. The [next test](../finetune/hand_lines/STREAMS84.md)
measures scheduling across two streams independently.

The [workstation verifier](../eval/combined77_verify.py) rebuilt
the expectation digests from the original arrays and archived raw
paths. The host had the same prior, bounds and compiled library.
All 624 graph replays, including 576 timed, were accounted for.
Including eager execution, the checks covered 6,603,379,200 FP32
bytes and 18,954 repeated line readings. No unexpected sign marker
was emitted. An independent review verified all array and path
digests, interval accounting, resources and paired statistics.
The GPU was released. No serving change was made.

| Private receipt | SHA-256 |
| --- | --- |
| Reference | `ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7` |
| Bundle | `48043cdf078e5aa41f59f5a48f9629fa4a91b95c4ea42af296611cce44336568` |
| Host transfer | `efd04e507f083807ebf30e9522ab6595f38c687e02b2ebe4b5948e5565668999` |
| GPU summary | `9b29db2e3480e4b09e97689a72f8bdb0f92f029da7a1fc52296d875f63edbe0b` |
| Verified statistics | `5e80f4a96b2c9f9581bb6dc787a8dcb36d63e3a56c55f0758f781f0028fd02e2` |
