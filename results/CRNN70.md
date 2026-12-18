# CUDA graph replay improves handwritten line inference

**Replaying nine CUDA graphs read 2,642 lines/s** versus 2,192 in the
paired asynchronous control, or 1.205× by median paired time. Every
measured round favored replay. Peak reserved memory in this phase was
4,642 MiB versus 2,750 in the earlier phase without graphs. Use this
approach for repeated offline runs when there is room for both buffers
and all captured shapes.

This [workload](../finetune/hand_lines/CRNN-BENCH.md) covers the
transform, model and full copy of FP32 outputs to ordinary host memory.
It excludes decoding, source documents, validation and services.
All four rows below start with the same 702 training-partition lines,
a single frozen [Original fit](HAND-VARIATION.md) at seed 1217 and
24 batches with their exact tails. Run one isolated L40S with
PyTorch 2.8.0 and CUDA 12.8, TF32 disabled and one Torch host thread.

## Two paired comparisons

| Phase | Method | Median ms | Lines/s | Peak allocated MiB | Peak reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Transfer | Blocking transfers | 328.23 | 2,139 | 484.80 | 2,750 |
| Transfer | Two asynchronous slots | 320.11 | 2,193 | 488.46 | 2,750 |
| Replay | Two asynchronous slots | 320.20 | 2,192 | 517.80 | 4,642 |
| Replay | Slots plus graph | 265.74 | 2,642 | 122.64 | 4,642 |

Each phase alternated the order of two full passes over eight rounds.
Asynchronous transfers improved all eight at a paired median of 1.026×
(range 1.023–1.029). Graphs improved all eight paired comparisons
(range 1.203–1.208). In the latter phase both arms retained the graph
pools. Each included two slots requesting 13,959,168 pinned host
bytes in total. Allocator peaks during replay do not capture graph
workspaces or indicate device headroom. Process high-water resident
memory ended at 1,272 MiB. These are measurements for one process.

An independent calculation from the recorded timings and hashes
reproduced all 16 paired wins and all 180 output digest comparisons.
The ratios below divide control time by candidate time within each round.

| Round | Blocking / slots | Slots / graph |
| ---: | ---: | ---: |
| 1 | 1.02547 | 1.20274 |
| 2 | 1.02655 | 1.20352 |
| 3 | 1.02593 | 1.20290 |
| 4 | 1.02271 | 1.20599 |
| 5 | 1.02473 | 1.20547 |
| 6 | 1.02864 | 1.20648 |
| 7 | 1.02703 | 1.20435 |
| 8 | 1.02568 | 1.20763 |

Setup took 1.928 s to verify and load the state, 0.032 s to read inputs
and 0.008 s to allocate buffers. Capturing took 0.435 s. At the observed
median paired saving of 54.45 ms, about eight full passes cover capture
alone. Additional warmup, verification and varying batch shapes can
increase that number. Never assume a new tail shape can use an existing
graph. The first comparison saved 8.26 ms per paired pass.

## Verification

The [observer](../finetune/hand_lines/bench_crnn.py) poisoned output
buffers before each pass. It verified all three per-width FP32 digests,
argmax paths and logical IDs against the older observations. This covered
36 passes including four warmups, 216 graph replays, 25,272 repeated
line readings and 2,934,835,200 bytes of predictions. Of 17.245 seconds
inside the benchmark, 11.333 were inference passes including warmups
and 3.170 were checks.

The [workstation verifier](../eval/crnn70_study.py) regenerated expected
digests from the old emissions, then checked all clocks, raw timing
pairs, transfer counts, reservations, replay counts and reported output
hashes. It did not need diagnostic labels. The unchanged FP32 control
remains the fallback. No model release or route changed.

| Private receipt | SHA-256 |
| --- | --- |
| FP32 and trace expectations | `36af20d982c7daef3fcd32a021bfbfefd2eeadb09951c3594680181c8331b903` |
| GPU summary | `94c18e17e2843ea08f9fa828389e135cea6b7d086d79c65190ba870a523c3896` |
| Verified timing | `9dd36a462c8901162052f82724b7062c6c9254f3d100e48b288be8c96bca262b` |
