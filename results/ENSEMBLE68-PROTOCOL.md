# Does bounding the ensemble search help on handwritten lines?

Measure the [strict bound](../finetune/hand_lines/ENSEMBLE-SEARCH.md)
against the same code scanning every extension. Both arms deliver the
same one weighted ensemble path per line. The
[earlier twelve-path workload](HAND-BEAM-TIMING.md) answers a different
question. No model fitting, input changes, label access or service.

Before timing, freeze the exact [56](HAND-BEAM.md) emission triples,
archived winning IDs, prior weights, per-block maxima, compiler and code.
Check the raw bytes of every ranked ID buffer, length and FP64 score
against the original portable weighted decoder. Require the same 702
winning ID lists as the archived Python implementation. Fail the
experiment on any difference. The original eight writer groups are
from the training partition of [BN-HTRd v4](../finetune/hand_lines/DATA.md).
This is a performance measurement only.

## Timing plan

Use the workstation, affinity 4–7 and the same Python environment as 60.
Run each phase with one and four threads, batch 32, 24 batches in original
width order including tails of 18, 10 and two. Warm each arm on all rows.
Run **12 complete paired rounds** per phase. Cycle the four position-
and predecessor-balanced orders from the synthetic benchmark three times.
Do not omit slow rounds. Recheck every result digest outside the clock.

1. **Primary.** From cached contiguous FP32 triples through validation,
   FP64 log probability mixture, worker creation, search and conversion
   to one raw winning ID list per row. Compare the median paired ratio
   of full scan to bounded at four threads. Report both thread counts,
   seconds, throughput, paired ranges and how often bounding helps.
2. **Secondary.** From cached FP64 mixtures to all 16 ranks, lengths and
   scores. Include thread creation. This isolates search costs under
   a different output contract. Time no reference scoring. Count live
   prefix merges and skipped extension positions separately.

Report build, prior fit, table and input packing costs separately. Never
infer service latency or model quality from warm CPU measurements.
