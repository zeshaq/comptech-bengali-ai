# CPU search for the weighted CTC ensemble · 68

The [earlier CPU comparison](PORTABLE-BEAM.md) computes twelve paths per
line. This experiment requests only the three-model ensemble's `beam_lm`
path. Both timing arms perform that same task. The old sources are
unchanged. All measurements below use invented channel sequences.

## Exact pruning at width 16

[The new search](ensemble_search.cpp) preserves the [frozen recurrence](DECODE.md)
and the width-16 approximation. Exactness here means retaining the same
prefixes as the full scan under the pinned floating-point operations.
The width limit can still remove the globally best transcription.

Each prefix has separate blank and nonblank log masses. Compute its stay
score from a blank or an unseparated repetition. Before any pruning, add
each live parent's incoming extension to its live child's nonblank mass.
A repeated label can extend only from blank. The language term applies
once per extension. The incoming contribution is essential even if it
would be too small to survive alone. In an invented two-frame check a
99.99% blank frame changes the winning string.

Each remaining extension has exactly one possible parent and cannot merge
into a stay. Maintain the best 16 distinct candidates in a heap. For any
group of labels from one parent we have the upper bound

```
extension = (source + frame[label]) + term[label]
upper     = (total  + max(frame[group])) + max(term[group])
```

Source is either the total log mass or its blank component, which cannot
exceed total. The two parenthesized floating-point additions are monotone
on these inputs and occur in the same order. The first check groups all
164 nonblank labels. The second groups blocks of 16, including the final
four. Skip a group only when the heap is full and its bound is **strictly
below** the worst retained score. Equal scores can still win on shorter
length or lexicographic unsigned ID order. No frame is skipped, no
probability is floored and all three reserved nonblank IDs participate.
The full-scan control compiles out the two bounds and visits every position
with the same merging logic, heap and arithmetic.

## Use and integrity

```python
import ensemble_search as e
prior = e.Prior(lm)
with e.compiled() as (lib, build):
    control = e.decode_full_scan(lib, batch, prior, 4)
    paths = e.decode(lib, batch, prior, 4)
    assert paths == control
```

Pass the existing `ctc_beam.CharacterLM` and contiguous finite FP32 arrays
of shape (N, 3, T, 165) in the frozen seed order. N is 1–32. The matched
timing uses T of 128, 192 and 256. Separately tested 320 and 384 frames
allow the wider fitting buckets. Preserve all frames including margins.
The caller verifies model, vocabulary, emission hashes and alignment
before passing arrays. Each output is an ordered list of N raw collapsed
nonblank integer lists. Apply logical interpretation once downstream.

`Prior` reuses the immutable portable suffix table and fingerprint.
Precompute one maximum per block plus one per history, 96 extra bytes
per history. Weights are finite and bounded in magnitude by 1e40.
Only the checked Python interface supplies these tables to the private
native function. `search` accepts contiguous float64 log weights with
1–384 frames, allowing impossible channels at negative infinity when
some channel remains possible on each frame. It returns IDs, lengths
and scores for all 16 ranks by default. Missing ranks have score negative
infinity. The normal decoder copies only rank one.

Use one or four threads. End-to-end decoding divides ordered rows into
contiguous shards with the caller and up to three workers. Each shard
computes the unchanged NumPy float64 log-softmax and equal probability
mixture, then its native search serially. A separate search-only call
uses native row workers on already mixed frames. Neither path parallelizes
an individual row. The checked C++17 build uses the compiler, helper
digests and flags in [portable_beam.py](portable_beam.py), including
`-ffp-contract=off` and `-fno-fast-math`. It checks the generated binary
before loading it from a fresh private directory under `/tmp`, then
removes it. Other toolchains or math libraries require new validation,
particularly for decisions close to one unit of floating-point precision.

## Synthetic verification and timing

From this directory, on four distinct physical cores on one socket, run
the following with Python 3.12.3 and NumPy 2.5.5.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest test_ensemble_search -v
taskset --cpu-list 0,1,2,3 python3 -B ensemble_search.py
```

The command emits an aggregate JSON receipt. Reuse only the fixed synthetic
generator from [benchmark_beam.py](benchmark_beam.py), seed 121756. Check
its 288 raw control outputs before timing. Pin the 24 selected winners,
the three mixed batches and every ranked path, length and FP64 score
against the unchanged portable implementation. Tests additionally
enumerate all surviving raw alignments for tiny inputs with independent
language counts. They cover uniform ties, sparse frames, extreme values,
delayed repeats, single-unit rounding gaps, short final blocks and long
buckets. Any changed result invalidates the run.

Each timing arm processes three batches of eight triples. Warm each arm
on all 24 lines. Then run eight paired rounds in a position-balanced
order with every directed adjacent arm pair twice. The first phase
times packed input validation through returned raw lists, including
mixtures, worker creation and joins. The separate search phase starts
from frozen mixtures and returns all 16 ranks, including their scores.
Exclude control verification, output hashing, fitting, table creation,
compilation and file I/O. Recheck the expected digests after every arm.

## Synthetic observations

An initial eight rounds showed large four-thread timing variation.
Three further fresh invocations repeated the same schedule. The table
includes **all 32 rounds** on CPU cores 0–3 of the shared workstation.
Times are medians in milliseconds for 24 lines. Ratios are medians and
ranges of the paired full-scan time divided by bounded time in each round.

| Phase | Threads | Full scan ms | Bounded ms | Paired ratio (range) | Bounded faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed triples to winners | 1 | 107.60 | 88.60 | 1.26× (1.02–1.73) | 32/32 |
| Packed triples to winners | 4 | 54.08 | 44.65 | 1.16× (0.45–3.74) | 22/32 |
| Mixture to 16 ranks | 1 | 37.63 | 16.64 | 2.30× (1.18–3.63) | 32/32 |
| Mixture to 16 ranks | 4 | 28.34 | 14.09 | 1.82× (0.19–7.95) | 23/32 |

Median one-time costs were 144 ms to fit the synthetic prior, 97 ms to
pack its terms and maxima and 1,184 ms to build the new decoder.
End-to-end bounded rates at median times were 271 and 538 lines/s.
All arms matched the frozen digests. In one 24-line pass the algorithm
resolved 40,930 parent-child links before pruning. Of 12,032,352 positions
in the subsequent nonblank scan, row bounds bypassed 4,578,880 and block
bounds bypassed another 6,998,596 (96.22% combined). These positions can
include links already resolved. Repeating invented triples measures
timing variability only. The four-thread gain was inconsistent and these
figures cannot establish performance on handwriting or service latency.

| Digest | SHA-256 |
| --- | --- |
| [Native source](ensemble_search.cpp) | `b471e34668a078739d7b7f55cd5589d9ddcdd8be278b9c7b37a5aa535c7259be` |
| Checked library | `33730b552821746250e3421611f8d9b01d3bce9db3f5a7f9332578789cd51ae2` |
| [Wrapper](ensemble_search.py) | `34acfae2f21124465ecb5bf1fa6876d1b33afd82f4a823a387105123266e46f1` |
| Packed prior | `90eced81c2e3f38f340262563f7b1f06475680cb34f513b14ddee1f4d8fef28b` |
| Prior maxima | `da45e83bac0379e658d5347fa1061dc6fbbc32d1a2b82235151f656d1d5806fe` |
| Mixed frame bytes | `200b502cb145efcf920ba12c7dd26bc06688876c0cdd1b633c6dcbb59682b718` |
| All 16 ranks, lengths and scores | `6fd6f4ab8d5e513b1f59fe7a5fee7a5e20a9f5bf220dfe0d8a6525844bf7c96a` |
| Exactly 24 raw winning lists | `2232a7c5c646fcc641e3c3efaf47b42ae703e576dba0b7241982b0ada2923369` |
