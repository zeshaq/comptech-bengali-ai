# Frozen Bongabdo margin transfer

The [study design](MARGINS88.md) precedes all new observations.
Use the [crop builder](../../eval/bong_crops88.py) at `2150b90` and
the [observer verifier](../../eval/bong_observe88.py) and
[paired scorer](../../eval/bong_score88.py) at `1e8dc10`. Keep raw
data, identities, weights, traces, page links and results outside Git.
Use owner-only storage. Keep the [Bongabdo attribution](../../scan-service/eval/BONGABDO.md)
with the crops, including grayscale conversion, margin adjustments,
resizing, padding and deduplication.

## Workstation preparation

Use Python 3.12.3 and disable CUDA. Run stage and replay in the study
79 CPU tensor environment with four threads. Set `BENCH74` to the
study 76 site-packages directory. A child process uses that environment
with Pillow 10.2.0, NumPy 2.5.5, OpenCV 5.1.0 and one thread. Keep
the original image stack separate from the CPU model stack. Each page
travels through a local pipe. Only coordinates and checksums return.
Prepare, freeze, decode, review and score in the study 76 environment,
with BLAS, MKL and OpenMP at one thread.

```sh
python -B -m eval.bong_crops88 "$LAB"
python -B -m eval.bong_crops88 "$LAB" --replay "$CROPS"
python -B -m eval.bong_score88 prepare "$LAB" --crops "$CROPS"
python -B eval/bong_observe88.py observer "$PRIVATE/emit_rows88.py"
```

| Artifact frozen before recognition | SHA-256 |
| --- | --- |
| Geometry stage | `41c266fa5b9b2939dc97da721389e3c2aa53ab213dcff43b283ae22efb143d3e` |
| Ordered page and line links | `97bddc2eb8d4277e4fb6c5e7b25eed10754705101a6f40837452a0f4bf899dd4` |
| Blind input inventory | `39cbc4b68b13918a2123656a081fdd52c6bd9910fc1a76abad11fcb47a9f849d` |
| Plan | `5648ff97b269d2b031a51f151ffe42471c16a6d113867461d8c1eecb3f819b25` |
| Private observer | `1d87da77c213cc69c498c72562d97e78310ec2b973f5b7cef7dbb295e83ca424` |
| Host bundle | `8f7da0a894a17538162fd0f1a012a873785d3849fb78fb222630bd2dba3376c1` |

Two independent preparations each reproduced the same inventory on
replay. A separate functional implementation using the release JPEGs
reproduced the edge states, all residuals, all 6,195 rectangles and
6,194 supported uses. Deduplication yielded 6,081 raster inputs. Of
these, 1,319, 3,024, 1,471, 223 and 44 use widths 512, 768, 1,024,
1,280 and 1,536. The Learned route exceeds the usable 1,520 pixels
on one proposal requiring 1,525. That line keeps its position and
receives an empty reading. This fails the prespecified coverage
condition before considering any text.

## Observation and verification

Use the study 79 isolated L40S environment with the read-only study 61
models. Verify the device is reserved, idle and locked before each
process. Transfer only the authenticated blind arrays, numeric input
inventory, attribution, code and checksums. Retain the five width
groups and every partial batch, 192 batches per seed. Use the original
observer settings. The only executable change to study 74's emitter
is the row limit. Preserve `summary.json`, `predictions.jsonl`,
`paths.jsonl` and the five logit arrays in ascending width order in
each host checksum list. Check each transfer against the host list.

```sh
python -B eval/bong_observe88.py freeze "$LAB" --inputs "$INPUTS" \
  --hosts "$SHA1217" "$SHA1218" "$SHA1219"
python -B eval/bong_observe88.py decode "$LAB" --inputs "$INPUTS" --pin "$EMITTED" --workers 8
python -B eval/bong_observe88.py review "$LAB" --inputs "$INPUTS" --pin "$EMITTED"
python -B -m eval.bong_score88 score "$LAB" --plan "$PLAN" --emitted "$EMITTED" \
  --decoded "$DECODED" --workers 8
```

The scorer first authenticates the new observations and the reviewed
decoder lock. It then opens the earlier sealed study 76 readings and
the page references. Compare the old and new Base by **occurrence**.
All Base images matched, although every one of the 2,065 crops had
different batch neighbors. Fold decimal digits one by one solely for
the descriptive script comparison. Preserve leading zeroes and use
the original script for every reading score.
