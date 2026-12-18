# Four host buffers retained 99.6% of handwriting throughput

**Use four reusable input and output slots for this offline workload.**
The pinned host payload fell **73.47%**, from 255.86 to 67.88 MiB.
The median paired speed ratio was **0.99598**. Seven of eight pairs
were slightly slower with four slots, but both run orders remained
above the required 0.95. The minimum sampled GPU headroom was
38.74 GiB against a 32 GiB requirement. All 128 passes matched
the original FP32 evidence, raw paths and logical readings.

These findings apply to the [fixed 702-line queue](../finetune/hand_lines/RING87.md)
with three frozen readers on one isolated L40S. The source is
BN-HTRd v4 training material from Md Ataur Rahman et al., CC BY 4.0.
See [attribution and modifications](../finetune/hand_lines/DATA.md).
The workload includes crops and processor-ready tensors. It gives
no estimate of page preparation, network time or application latency.

## What changed

Both methods alternate the 24 batches between two CUDA streams with
separate graph outputs. Full allocates an exactly sized pair of
page-locked host buffers for each job and submits all 24 up front.
Four keeps at most four jobs outstanding, with capacity for a batch
of 32 width-1,024 images in each slot. After the oldest transfer
finishes, the CPU hashes its FP32 bytes and decodes the lines before
allowing the next job to reuse those buffers. Each short tail keeps
its original size. Neither method sorts or drops inputs.

| Capacity or measured peak | Full | Four |
| --- | ---: | ---: |
| Pinned input bytes | 23,715,840 | 6,291,456 |
| Pinned output bytes | 244,569,600 | 64,880,640 |
| Total pinned staging bytes | 268,285,440 | 71,172,096 |
| Maximum resident process memory, MiB | 1,998.88 | 1,781.76 |
| Peak GPU allocation during timed graph work, MiB | 239.44 | 239.44 |
| Peak GPU reservation during timed graph work, MiB | 4,408 | 4,408 |

The overall GPU allocation peak including warmup was 768.53 MiB.
Pinned capacity measures the explicit staging tensors. It excludes
allocator caches, pageable inputs, model parameters and other process
memory. Reuse reduced capacity by 197,113,344 bytes. Transfer volume
per pass stayed at 23,715,840 bytes to the device and 244,569,600
bytes back. A longer queue still needs storage for its source and
the application's retained results.

## Paired timing

Each process ran in a fresh container. For each arm we report
the median of five complete timed passes after two eager passes and
one graph warmup. Ratios divide Full time by Four time within a pair.
We alternated which process ran first.

| Pair | First | Full ms | Four ms | Speed ratio |
| ---: | --- | ---: | ---: | ---: |
| 1 | Full | 710.739 | 714.727 | 0.99442 |
| 2 | Four | 715.378 | 718.843 | 0.99518 |
| 3 | Full | 714.858 | 720.753 | 0.99182 |
| 4 | Four | 721.610 | 718.511 | 1.00431 |
| 5 | Full | 718.415 | 724.053 | 0.99221 |
| 6 | Four | 719.080 | 720.193 | 0.99845 |
| 7 | Full | 720.097 | 720.500 | 0.99944 |
| 8 | Four | 720.071 | 722.400 | 0.99678 |

The ratios had medians of 0.99332 with Full first and 0.99762
with Four first. Omitting one whole pair at a time gave a median
ratio range of 0.99518–0.99678. Median process times were 718.747
and 720.346 ms, equivalent to 976.70 and 974.53 prepared lines/s.
The difference between these rates and the median paired ratio
comes from taking medians in different orders.

### Where time went

Each entry is a separate median in milliseconds. Startup statistics
use the eight fresh processes for each arm. Steady-state statistics
use all 40 timed passes per arm. The medians need not add to the
median total. The CPU always consumed results in input order.

| Stage | Full ms | Four ms |
| --- | ---: | ---: |
| Startup, load | 2,244.01 | 2,203.96 |
| Startup, prepare decoder | 672.29 | 670.59 |
| Startup, allocate staging and runner | 82.74 | 24.00 |
| Startup, graph capture | 1,154.13 | 1,192.41 |
| Clear before timing | 29.92 | 9.10 |
| Submit | 31.62 | 25.39 |
| Wait for ready batches | 188.27 | 194.24 |
| Update FP32 digest | 162.17 | 161.76 |
| Decode on four CPU threads | 335.30 | 338.69 |
| Final drain | 0.26 | 0.24 |
| Complete timed pass | 718.12 | 720.44 |
| Verify after timing | 23.36 | 23.38 |
| Median batch completion interval | 24.82 | 25.74 |
| 95th percentile completion interval | 60.36 | 60.73 |

The [earlier stream comparison](STREAMS84.md) used a different timing
boundary. Here the digest alone took about 162 ms per pass. Both
methods paid that cost inside the timer because a reused slot loses
its previous contents. The fixed CPU work and transfers can overlap.

## Verification

The 80 timed passes covered 56,160 lines and 1,920 graph executions.
Including eager and warmup passes, the device processed 89,856
line occurrences. Every pass checked all 702 lines, including the
three short tails. Hashes covered 31,304,908,800 FP32 bytes in total.
All 3,072 batch events were accounted for, evenly split between the
two streams. No malformed markers appeared. Headroom comes from
320 process samples and 32 opening or closing device observations.
The GPU returned to 45,458 MiB free when the jobs ended.

A separate checker matched 1,517 recorded values, including the
transfer ledger, paired calculations, resource bounds and decision.
This audit used the sealed receipts. Per-pass raw verification ran
in the original process before slots were overwritten. See
[execution instructions](../finetune/hand_lines/RING87-RUN.md).

| Evidence | SHA-256 |
| --- | --- |
| Ordered FP32 triples | `227f6fcba43f812b5d186779846346fe3226b025525622288f2ca5f0f2a279d6` |
| Sixteen process receipts | `e4138d2b1a5e568ed7ca57080443ab46e65531e10fee95ce905bf10731312e5d` |
| Paired score | `7ce76ca811c587d0a5703b64b877272ceb05590962733d4d2eebfc16acd88129` |
| Independent audit | `e6872dbcf8ba709a877d15d209affe973412ef093a4016d2e8655aa998538587` |
