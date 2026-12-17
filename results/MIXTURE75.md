# Faster handwriting decoding from three stored outputs

**The four-thread CPU decoder reached 825 lines/s, up from 682.**
Combining the three model outputs more efficiently reduced median
time for 702 lines from 1.030 to 0.851 seconds. The [bounded
search](ENSEMBLE68.md), trained character prior and all winning
sequences stayed the same. Use this converter for repeated offline
decoding on the checked stack. Keep the previous converter for
reproduction and as the fallback on other stacks.

## Timing

| Task | Workers | Previous s | New s | Previous lines/s | New lines/s | Paired speedup | Faster rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Winning sequence | 4 | 1.030 | 0.851 | 682 | 825 | 1.260× | 11/12 |
| Winning sequence | 1 | 2.205 | 1.665 | 318 | 422 | 1.316× | 11/12 |
| Combined probabilities only | 4 | 1.006 | 0.738 | 698 | 951 | 1.343× | 12/12 |
| Combined probabilities only | 1 | 1.783 | 1.340 | 394 | 524 | 1.345× | 12/12 |

The primary paired speedup is the median of 12 same-round ratios.
Dividing the two median times gives 1.209×. Shared workstation load
varied. The four-thread ratio ranged from 0.948 to 2.571, with medians
of 1.363 when the previous decoder ran first and 1.120 when the new
decoder ran first. Leaving any one round out gave 1.163–1.356×.
This passed the [predeclared timing check](MIXTURE75-PROTOCOL.md).
The four-worker conversion-only control copies each computed shard.
The two tasks produce different outputs. Do not subtract their times
to estimate search cost or multiply this speedup by a GPU speedup.

| Round | Winners, four | Winners, one | Conversion, four | Conversion, one |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0900 | 1.4116 | 1.1818 | 1.4070 |
| 2 | 1.4873 | 1.4048 | 1.0958 | 1.3210 |
| 3 | 1.0231 | 1.3367 | 1.9484 | 1.3175 |
| 4 | 1.0481 | 1.4081 | 1.9698 | 1.3315 |
| 5 | 1.3686 | 1.3249 | 1.4624 | 1.4256 |
| 6 | 1.3696 | 0.9909 | 1.9210 | 1.3578 |
| 7 | 1.1633 | 1.2161 | 1.3650 | 1.3324 |
| 8 | 2.5711 | 1.1571 | 1.1942 | 1.2735 |
| 9 | 0.9481 | 1.4402 | 1.3207 | 1.3598 |
| 10 | 1.4490 | 1.2946 | 1.5102 | 1.4211 |
| 11 | 1.3561 | 1.3068 | 1.2330 | 1.4626 |
| 12 | 1.1494 | 1.2242 | 1.2256 | 1.1968 |

## Equality checks and scope

The [converter](../finetune/hand_lines/mixture75.py) reuses working
buffers, checks the input once per batch, keeps class reductions
contiguous and orders the two operands within each log addition.
It preserves the order of the three readers. In an independent
synthetic check, four of six seed permutations changed probability
bits. None of the original-order comparisons differed across
12,735,360 FP64 entries at one and four threads. That check covered
all five frame widths, finite extremes, ties, subnormal values,
different alignments and a full 32-line batch.

The [timing run](../eval/mixture75_timing.py) used 24 batches of
stored internal development outputs. Both worker counts matched all
reference mixture and rank digests before timing. The harness checked
every warm and measured output against the study 68 proof. It aborts
on a mismatch and retains the expected digests and timings. It does
not retain a separate hash per pass. Independent recalculation from the
receipts reproduced the proof and all paired statistics.

The decoder uses 11,234 fit lines to rebuild the fixed character prior.
No network weights were trained here. Setup took 1.056 s for the prior,
0.251 s to pack the two prior representations, 0.295 s to pack inputs,
1.821 s to prepare reference mixtures and 1.121 s to compile the bounded
search. Timed passes exclude setup and verification. The measured task
starts with cached FP32 triples and stops at raw IDs or FP64 mixtures.
Page preparation, neural inference, transport and application checks
remain separate.

## Reproduction

Use Python 3.12.3 and NumPy 2.5.5 with the same native compiler,
affinity and [emissions](HAND-BEAM.md) as study 68. Choose a private
empty output folder outside Git. Use the digest printed by the first
invocation as PIN.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4-7 "$PY" -B eval/mixture75_timing.py "$LAB" "$OUT"
taskset -c 4-7 "$PY" -B eval/mixture75_timing.py "$LAB" "$OUT" --pin "$PIN"
```

| Private receipt | SHA-256 |
| --- | --- |
| Input lock | `0b48d32d79541c417c5212769c9f35e1e2b461030d3222cde11c0f4d002d6a30` |
| Timing | `e00e298ebbe0953772e4eea5502709f98c72d120fce5aa175aab65f50eea3230` |
