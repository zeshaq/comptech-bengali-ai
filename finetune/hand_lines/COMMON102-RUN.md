# Reproduce the shared-pixel handwriting comparison

Use the [frozen plan](COMMON102.md) at `edcc6e5` and the [study 98
runtimes and paths](GUARD98-RUN.md). Work in a private owner-only
lab copy with the original guarded observations, model lock,
study 67 pages and geometry, prior source, scores from 98 and 101
and the original line inventory. Keep credentials, images, weights
and every per-item result outside Git. Start with no `common102`
or `common102-control` folder and a fresh destination for scoring.
Use the shell environment and variables M, P, L and V from study 98.

## Preserve all slots

Verify the [image builder](../../eval/hand_common102.py) from
`063a5c6`. Use the image environment for this stage, the decoder
and the scorer. The first pass recreates both original endpoints.
The second replaces only the pixels outside the intersection.
Replay runs both passes again in a separate temporary directory.

```sh
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1
C="$L/common102"
R="$L/common102-control"
CROPS=52b3e22fdd2755be8df4f339f35eb017ca2be350b1db30c86387560daa5df557
INPUTS=d1256fdea4e0560b5d53ce0741298152fd52bd25f30161106e7156f483a9d967
FULL=0ff8918d55bf3ba36a66d34de5c6f7498217126ed7a732da12b2bba83268e0e4
export PYTHONPATH=/usr/lib/python3/dist-packages
taskset -c 12-15 "$P" -B -m unittest eval.test_hand_common102 eval.test_hand_crops98
taskset -c 12-15 "$P" -B -m eval.hand_common102 "$L"
taskset -c 12-15 "$P" -B -m eval.hand_common102 "$L" --replay "$CROPS"
```

An independent build predicted the input manifest and every summary
count from the pinned grayscale PNGs, archive links and slot arrays.
Compare both before starting a new observation. The original B and G
records point directly to BC and GC through the same width and
zero-based slot. The new panel contains 1,408 distinct padded rasters
in 1,409 positions. Resizing changed both slots for 383 proposals,
Base alone for 119 and Guard alone for 167. Neither changed on 36.

| Fixed artifact | SHA-256 |
| --- | --- |
| CROPS | `52b3e22fdd2755be8df4f339f35eb017ca2be350b1db30c86387560daa5df557` |
| INPUTS | `d1256fdea4e0560b5d53ce0741298152fd52bd25f30161106e7156f483a9d967` |
| FULL, original inputs | `0ff8918d55bf3ba36a66d34de5c6f7498217126ed7a732da12b2bba83268e0e4` |
| Independent preprocessing proof | `eef7ab2db232a589aac2fe192e911a127e3ef008d0ae96e87b5a0d50ea3e29e1` |

## Reproduce and intervene

The original control can run separately while the image comparison is
prepared. Use its unchanged [observer](observe98.py), then the [new
observer](observe102.py) from `0e8bdca`. Keep the three processes
sequential within each arm. Store their printed SHA-256 values in
order as R1, R2, R3, C1, C2 and C3. Timed receipts differ on a rerun.
The full control must reproduce the files in `guard98/emissions` apart
from the timing-bearing summaries. Both observation sets use the
same 47 batches, with final sizes 23, 4, 2 and 4 in width order.

```sh
taskset -c 24-27 "$M" -IB finetune/hand_lines/test_observe102.py
mkdir "$R" "$R/emissions" "$C/emissions"
for run in "$R" "$C"
do
  if test "$run" = "$R"
  then
    program=observe98.py
    blind="$L/guard98/inputs"
    pin="$FULL"
  else
    program=observe102.py
    blind="$C/inputs"
    pin="$INPUTS"
  fi
  for seed in 1217 1218 1219
  do
    tag="both-$seed"
    taskset -c 16-19 "$M" -IB "finetune/hand_lines/$program" \
      --checkpoint "$V/$tag" --lock "$V/models.lock" --seed "$seed" \
      --blind "$blind" --inputs "$pin" --out "$run/emissions/$tag"
  done
done
```

## Check both searches and the fixed losses

The [blind decoder](../../eval/hand_common102_decode.py) at
`399ea84` checks all six runs, the original observation lock, the
control outputs and all unchanged slots. Supply the digest from
`freeze` as EMITTED, the two search digests as NATIVE and PYTHON,
and the digest from `review` as DECODED. Run the searches concurrently
on the listed separate cores or sequentially. Verify the common
trace digest before scoring. The [scorer](../../eval/hand_common102_score.py)
at `e88ca34` writes only `scores/common102-fixed.json`. Preserve
the original output of `5985218` if present. It reported the same
4,320 values but used the full population for the possible pattern
count in the primary summary. Timings propagate through the two
locks to the score receipts. On a new run compare the shared trace
digest, the parity checks, the full tables and the fixed loss tables
with the recorded results. The timed locks and score file hashes are
specific to each run.

```sh
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=eval.hand_common102_decode
taskset -c 12-15 "$P" -B -m unittest eval.test_hand_common102_decode \
  eval.test_hand_guard98_decode eval.test_hand_common102_score eval.test_hand_paired101
taskset -c 12-15 "$P" -B -m "$D" "$L" freeze "$INPUTS" "$R1" "$R2" "$R3" "$C1" "$C2" "$C3"
taskset -c 12-15 "$P" -B -m "$D" "$L" native "$EMITTED"
taskset -c 16-19 "$P" -B -m "$D" "$L" python "$EMITTED"
taskset -c 12-15 "$P" -B -m "$D" "$L" review "$EMITTED" "$NATIVE" "$PYTHON"
taskset -c 12-15 "$P" -B -m eval.hand_common102_score "$L" "$DECODED"
```

| Recorded evidence | SHA-256 |
| --- | --- |
| EMITTED | `56629d5ca892ab5d8611d3d4e64fc70fa1780985d3267fc88fee491f65b14ca7` |
| NATIVE | `1dfd5bd5643bf1bb465111b6a745adbf1d906942c73f06a7b06814b90bf6cf26` |
| PYTHON | `badb8546341856103a6ebae054ebc82f0eb64157cf97b9c3b9191a819666f4bc` |
| Shared traces | `9ff8160a8e49698ade239b6bf0701d7e42cd0527d5f577a94c7d9258dbba6655` |
| DECODED | `b3918b2724207ba79a489757617906e1ca9e423891cd8af2648286683b8e091f` |
| Initial full-position score | `575478400a279d4ee6d864d12c7efda3c3e69245e398650b42597c7a418af37a` |
| Fixed-loss score | `9f00b34cf4b583ca8397724c79ea9e6dff356850dbebfa1d3f26fff25ce018c8` |
| Independent score | `dfb04d239406d87c0ed462867a9c70e4e3ba071e19967a3665f7190b1cd0708c` |
| Independent fixed losses | `c0eb57e5c8d9b71ed8e18899569ef4c5f9a78a550f365a863bd4fe321dc2e9f3` |

The independent scorer walked the optimal edit graph backward,
recording which reference positions every path crossed correctly
and which totals were reachable. It checked 1,550 archived values,
then produced separate results for all positions and for the original
endpoint losses. Both private audits reproduced byte for byte.
See [the result](../../results/COMMON102.md) for the observed bounds
and the limits of this comparison.
