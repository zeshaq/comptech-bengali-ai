# Exact CPU probability mixing on synthetic emission triples

The [candidate](mixture75.py) keeps the [study 68](ENSEMBLE-SEARCH.md)
model interface, seed order and bounded width-16 CTC search. These
checks used only invented floating-point arrays and a neutral synthetic
prior. Validation on the original emissions is a separate experiment.

## Interface

```python
import ensemble_search as original
import mixture75

logs = mixture75.mixture(batch, threads=4)
with original.compiled() as (lib, build):
    paths = mixture75.decode(lib, batch, prior, 4)
```

Pass an aligned C-contiguous FP32 ndarray of shape (N, 3, T, 165).
N is 1–32 and T is 128, 192, 256, 320 or 384. Leave the array unchanged
throughout the call. Both paths call the original whole-batch validation,
which proves every seed matrix has the required shape, type and finite
values. This makes a second finite check on the same row unnecessary.
The mixer returns one new C-contiguous FP64 array of shape (N, T, 165).
It defaults to one thread. Both functions support thread counts 1 and 4.

The decoder takes the same checked library and `original.Prior` as
study 68. It calls the original plan checks and serial bounded search
on each ordered shard and returns raw winning ID lists. One caller and
up to three workers process disjoint rows. Results retain input order.
No change to prior construction, model outputs or prefix pruning is
required. Use the original mixer and decoder to roll back.

## Arithmetic and memory

* Keep every full 165-class row contiguous. Convert all three seeds into
  one reusable FP64 buffer. Preserve the original maximum subtraction,
  exponential, class sum, natural logarithm and subtraction in that order.
  Use a second buffer for the exponentials. For T above 192 work on two
  equal blocks of complete frames to keep those buffers below 1.46 MiB
  combined per worker. Smaller normalization buffers and final outputs
  add to that footprint.
* Apply NumPy `logaddexp` to seeds 1 and 2, then to their result and
  seed 3, before subtracting `math.log(3)`. No stacking of three
  normalized outputs is needed. Reuse the exponential buffer to present
  the larger and smaller operands in consistent order within each pair.
  For finite inputs under round-to-nearest, reversing a subtraction
  reverses its sign and preserves its magnitude. The larger operand and
  absolute difference entering the correction remain the same, including
  the equality branch for signed zero. This arrangement aims to improve
  branch predictability. It preserves which pair is evaluated first.
* Replacing `logaddexp` with a separate vectorized exponential and
  `log1p` changed low bits in an exploratory synthetic check. Keep the
  exact ufunc and verify all bits on any other runtime, CPU or math
  library. Assume default NumPy floating-point handling.

## Synthetic controls

Use Python 3.12.3 and NumPy 2.5.5 with the checked study 68 native build.
From this directory run the following on four physical cores.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 12-15 "$PY" -B -m unittest test_mixture75 -v
taskset -c 12-15 "$PY" -B benchmark_mixture75.py
```

All six [test groups](test_mixture75.py) passed. They cover all time
buckets, the largest batch, uneven shards, read-only inputs, reordered
seeds, ties, signed zeros, subnormals, likelihood gaps around underflow,
finite FP32 extremes and random finite bit patterns. Compare unsigned
64-bit views of every mixture. Reject wrong dtype, shape, alignment,
contiguity, nonfinite input and invalid thread counts. A five-row native
check compared raw winners and all 16 ranks, lengths and score bytes.

The [timing program](benchmark_mixture75.py) uses seed 7505 and 126
invented triples. At each of 128, 192 and 256 frames it runs a full
batch of 32 then a tail of 18, 10 or 2 respectively. The seeds share
a random component and receive a larger blank logit on alternate frames.
The only prior is one root table of zero weights. The ordinary packer
validates that table. No label sequences or model training enter the run.

Each phase starts with an untimed control pass and a warm-up for each
arm. Run eight paired rounds in balanced order. Include input validation,
output allocation, worker creation and joins. Recheck each output hash
outside timing. The one-thread reference uses the original public mixer.
For four threads only, the reference mixer uses the original validated
worker on disjoint shards, then concatenates results to meet the contiguous
output contract. The new mixer writes directly into that output. The
winner phase compares the two decoder entry points directly and includes
search and conversion to ID lists. It needs no concatenation adapter.

## First synthetic timing

Times are median milliseconds per 126 lines. Ratios are the median and
range of the eight paired original times divided by candidate times.
The shared workstation had no exclusive core reservation. The four-thread
winner comparison includes two slower rounds. The random emissions and
neutral prior can have very different branch behavior from handwriting.
These figures measure CPU code on synthetic inputs only.

| Output | Threads | Original ms | Candidate ms | Paired ratio and range | Faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixture | 1 | 384.73 | 310.19 | 1.29× (1.16–1.47) | 8/8 |
| Mixture | 4 | 258.43 | 154.87 | 1.43× (1.07–2.02) | 8/8 |
| Winners | 1 | 592.99 | 478.29 | 1.25× (0.98–1.58) | 7/8 |
| Winners | 4 | 210.65 | 182.58 | 1.27× (0.93–1.44) | 6/8 |

All measured milliseconds, rounded after computing statistics, follow.
Each pair of columns gives the original and candidate in that order.

| Round | Mix 1 | New 1 | Mix 4 | New 4 | Decode 1 | New 1 | Decode 4 | New 4 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 379.201 | 258.367 | 158.414 | 110.278 | 604.925 | 477.473 | 305.242 | 245.083 |
| 2 | 393.527 | 335.429 | 270.275 | 172.633 | 476.001 | 483.471 | 191.493 | 139.747 |
| 3 | 357.362 | 307.372 | 297.986 | 255.316 | 595.982 | 482.666 | 196.212 | 151.779 |
| 4 | 390.111 | 273.983 | 218.143 | 203.401 | 505.457 | 379.050 | 246.712 | 171.153 |
| 5 | 361.121 | 269.839 | 260.326 | 137.113 | 473.648 | 369.800 | 207.002 | 208.403 |
| 6 | 379.351 | 313.016 | 256.525 | 127.231 | 597.382 | 378.752 | 254.423 | 178.872 |
| 7 | 449.006 | 344.570 | 150.309 | 115.984 | 593.033 | 479.112 | 199.905 | 186.298 |
| 8 | 449.985 | 350.496 | 355.838 | 250.282 | 592.953 | 483.981 | 214.303 | 231.565 |

| Synthetic check | SHA-256 |
| --- | --- |
| Emission batches | `030ec12a0636cf49c45980c8b4ddc39f70747885c894d3031729f40eb156dbbc` |
| Mixtures | `be0b7ab438f970c23d8f2a4a3ffe5d401f847f9d2a48b4aea48d7074d9f4a366` |
| Root prior | `5bc633d52bc4345c9cc4ea7cf49422a85a9fe401faf3239ef72b53aa0dd667ee` |
| Raw winning IDs | `26fa5f3793751811c27fcd652003939ac06be534d8c53e48bebdd50346ab348d` |
| Original library | `33730b552821746250e3421611f8d9b01d3bce9db3f5a7f9332578789cd51ae2` |
