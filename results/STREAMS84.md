# Two CUDA streams for offline handwritten lines

**Throughput rose from 856 to 1,000 prepared lines per second** on
one L40S. Alternating batches between two streams saved a median
118.70 ms per 702 inputs. All twelve pairs favored the change.
All 28 passes matched the original three readers' FP32 outputs and
the exact CPU decoding results. Keep two streams for this repeated
offline workload when memory permits. Retain the one-stream control.

## Timing and scope

The [plan](../finetune/hand_lines/STREAMS84.md) kept both sets of
device buffers and all twelve CUDA graphs resident in both arms.
Both paths in the [runner](../finetune/hand_lines/bench_streams84.py)
start with ordinary host arrays, submit the same 24 batches, use a
separate event for each batch and start decoding each one in order
as it arrives. One submitting thread enters a stream context for
each job. The only scheduled difference is whether every job goes
to the first stream or alternate jobs go to the second one.

Each batch runs all three [Both models](HAND-VARIATION.md) in seed
order. CPU decoding uses four threads with the [fixed arithmetic](MIXTURE75.md)
and [bounded search](ENSEMBLE68.md). Time ends after raw paths are
ready and the device is drained. Reading files, extracting lines,
interpreting text and calling any service are outside the clock.
These times cannot establish hardware concurrency or page latency.
The study uses the same 702 [training-internal BN-HTRd inputs](../finetune/hand_lines/DATA.md)
as the [earlier overlap experiment](TRIPLE77.md).

| Median per pass | One stream | Two streams |
| --- | ---: | ---: |
| Submit | 6.61 ms | 7.32 ms |
| Wait on events | 469.02 ms | 347.50 ms |
| CPU decode | 343.99 ms | 347.75 ms |
| Drain | 0.31 ms | 0.32 ms |
| Full measured pass | 819.85 ms | 701.88 ms |
| Clear buffers outside timing | 27.10 ms | 26.66 ms |
| Verify outside timing | 331.65 ms | 332.83 ms |

Separate medians need not sum to the median total. One stream went
first in odd pairs. The median of paired speed ratios was **1.16942×**.
The medians were 1.16943× with one stream first and 1.16916× in
the other order. Omitting any one pair gave 1.16866× to 1.17018×.

| Pair | Single ms | Dual ms | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 817.82 | 697.44 | 1.17261× |
| 2 | 817.00 | 696.98 | 1.17219× |
| 3 | 818.76 | 699.68 | 1.17019× |
| 4 | 820.10 | 697.43 | 1.17590× |
| 5 | 819.68 | 700.21 | 1.17062× |
| 6 | 819.79 | 703.07 | 1.16602× |
| 7 | 819.76 | 701.45 | 1.16866× |
| 8 | 820.40 | 702.32 | 1.16814× |
| 9 | 819.91 | 704.38 | 1.16402× |
| 10 | 820.57 | 705.58 | 1.16298× |
| 11 | 820.32 | 703.95 | 1.16531× |
| 12 | 822.19 | 702.61 | 1.17018× |

## Memory and verification

The fixed extra device payload was 4,448,256 bytes of input and
45,872,640 bytes of output. The GPU allocator also held graph
workspaces and unused space. Compared with the earlier study,
peak reservation rose from 2,250 to 4,408 MiB and measured peak
allocation from 159.18 to 239.44 MiB. Both timing arms here had
the same peaks. Including preparation and eager runs, peak allocation
was 768.53 MiB. Minimum free memory in 60 device samples was
39,671.38 MiB, above the 32 GiB rule. The earlier minimum was
42,241.38 MiB. Across-study comparisons include process and runtime
variation. An instantaneous low point can be missed by sampling.
Both arms reused the same 23,715,840 pinned input bytes and
244,569,600 pinned output bytes.

The PyTorch 2.8.0+cu128 process used FP32, TF32 off and a single
Torch host thread. Loading took 2.218 s, preparing the CPU decoder
0.679 s, allocating buffers 0.081 s and graph capture 1.023 s.
Separate eager passes took 1.534 and 1.325 s. Graph warmups took
1.087 and 0.960 s. The full run took 37.473 s within the harness.

The [workstation verifier](../eval/streams84_verify.py) compared
6,847,948,800 FP32 bytes and 19,656 repeated readings through their
digests. The ordered raw winners and logical IDs all matched and
there were no malformed markers. Of 624 graph replays, 468 used
the first stream and 156 the second, including warmups. The 576
timed replays split 432 and 144. Across the two schedules, eleven
stream and shape combinations actually ran. The second stream's
768-pixel tail of ten stayed resident but unused. The 1.05× speed,
nine-win, both-order, correctness and memory requirements all passed.
A second implementation independently reproduced the path and array
checks against the reference, timing statistics, memory and decision
from the raw summaries. The GPU was released. Serving is unchanged.

| Private receipt | SHA-256 |
| --- | --- |
| Reference | `ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7` |
| Bundle | `4dd1ea81aa054ec71daacbad3c942aa45f5276d060ef2513bb70765ec7be0e09` |
| Host transfer | `962d67a229508f72a026be32837d6d2cb6ea88a88cc610a0cd3fc793595b1e10` |
| GPU summary | `0f1de97fac101d4f1a14f7ebc8d71400883a808feba5779540af47491d413dd1` |
| Verified statistics | `013fd65b996063d0e087840cdff9c1bc2514aa759adfb604c4bd5afb53d52017` |
