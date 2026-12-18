# Faster ensemble decoding on cached handwriting outputs

**The four-thread decoder took 1.01 seconds for 702 lines, down from
1.26 seconds.** The median paired speedup was 1.26×, with an improvement
in 11 of 12 rounds. All winning IDs, all 16 ranks, lengths and scores
matched the frozen controls. The speedup belongs to the CPU decoder.
It excludes the recognizer, page analysis, transfer and service costs.

## Comparison

The [protocol](ENSEMBLE68-PROTOCOL.md) used the
[existing emissions](HAND-BEAM.md) on the internal training split.
For each line, combine the three original models' frame probabilities
and return a single winning sequence with the fixed character prior.
Both arms implement the same width-16 prefix search. See
[the bound and its limits](../finetune/hand_lines/ENSEMBLE-SEARCH.md).
Neither arm produces the other eleven paths requested in the
[earlier benchmark](HAND-BEAM-TIMING.md), so the speedups do not compound.

| Work per pass | Threads | Full scan s | Bounded s | Bounded lines/s | Paired ratio and range | Faster rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Triples to winner | 1 | 2.682 | 2.150 | 327 | 1.28× (1.11–1.61) | 12/12 |
| Triples to winner | 4 | 1.256 | 1.010 | 695 | 1.26× (0.96–1.71) | 11/12 |
| Mixtures to all ranks | 1 | 1.081 | 0.471 | 1,490 | 2.29× (2.15–2.72) | 12/12 |
| Mixtures to all ranks | 4 | 0.583 | 0.313 | 2,245 | 1.99× (1.22–2.84) | 12/12 |

Times and ratios are medians across all timed rounds. The second
phase starts from precomputed mixtures and keeps scores and alternatives.
It shows why speeding up the search alone gives a smaller benefit after
probability conversion and worker coordination. The two phases have
different outputs and thread organization. Their timings cannot be
subtracted to estimate the exact time spent on other tasks.

The search resolved 864,168 live parent-child links before pruning.
In the subsequent scan of 322,389,560 extension positions, whole-row
bounds bypassed 160,619,960 and block bounds a further 143,130,660,
or 94.22% combined. These positions can overlap already resolved links.
Every frame was retained. This is an exact match to the fixed beam,
which is itself an approximation to exhaustive sequence search.

## Reproduction

Use the [timing harness](../eval/ensemble68_timing.py) on the same
four physical cores, with a fresh private directory outside Git.
Pass the printed SHA-256 of the first invocation as `PIN` in the second.
Run on the workstation with the verified Python and build tools.

```sh
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4-7 "$PY" -B eval/ensemble68_timing.py "$LAB" "$OUT"
taskset -c 4-7 "$PY" -B eval/ensemble68_timing.py "$LAB" "$OUT" --pin "$PIN"
```

Compilation took 1.101 seconds, fitting and packing the prior 0.889
and 0.107 seconds, and packing the cached triples 0.150 seconds.
The secondary phase precomputed mixtures serially in 1.710 seconds.
The protocol's restriction on fitting and label access applies to the
neural reader and the diagnostic references. The procedure rebuilt
the fixed prior from 11,234 training targets. Setup and verification
stayed outside the timed passes. Other short CPU tests ran on this
shared host, so affinity did not guarantee exclusive use of the cores.

An independent implementation checked the weighted recurrence on
325 synthetic cases, including equal scores, repeated characters,
missing histories and 384 frames. It also checked the maximum 32-row
batch with one and four threads. On real cached data the baseline
library supplied the reference for all 11,232 ranked entries in each
second-phase pass. Its winners matched the earlier Python results
before timing. Comparisons include all score bits. A separate receipt
audit checked 96 timed passes and eight warmups and reproduced every
paired statistic.

| Private receipt | SHA-256 |
| --- | --- |
| Input lock | `82ad3d9a68e1d6fc59d6b35804d0e32ff4775e0a48c42416f128a89d3f2f698a` |
| Winning raw IDs | `32600b9a112842479ced6326fd111e21090ec740eb285e66bbef44960cc96dab` |
| Full ranks | `95d6faa03b7409c5a53e9a958033fa96b668e84845103867685bebcbbdc77826` |
| Timing and environment | `1d24f503f1b87538519863342838cfffb58eb1adef046641efc9b209fee57b70` |
