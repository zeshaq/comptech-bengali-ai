# Projection reuse with intact training batches

## Separate experiment · 17 December 2026

The [original reshuffle](OCR-PROJECTION-REUSE.md) stays closed to reuse.
Under strict Torch, 10,417 of 15,492 training images changed projected
BF16 bytes after regrouping. All 1,937 training batches had at least one
change. Only the 126 unchanged development batches matched. The reviewed
aggregate audit SHA-256 is
`da2f9089305954a6e744014ea0a841bf216430744c19d6bfc9043ad7b4c3d369`.

`fields11-packed-v1` asks a different question. Keep the original
first shuffle of 15,492 rows with Python seed 1217, then use the same
RNG to permute 1,936 intact eight-image batches. Keep all row positions
within a batch. Leave the four-row tail last and development in its
original order. This fixes which examples share a token-normalized
gradient. The same four examples receive the final zero learning rate
on their second visit. Other examples can change update position,
padding and loss weighting relative to the earlier recipe. Only compare
learned bytes **within this new schedule**. No model selection follows.

## First gate · CPU

The [builder](../finetune/ocr_adapter/packed_build.py) accepts the
`source24` archive of `ea07a6c9c95d87aba0295e7bfb4365861484e347`.
It verifies the archive marker and eight source digests before making
unique text substitutions in memory. Both training and CPU replay use
[one schedule helper](../finetune/ocr_adapter/packed_schedule.py).
Generated variants disable their standalone training entry points.
Original code, receipt files and order pins are left alone.

On the private workstation, set `ARCHIVE` to that source-only archive.
Use fresh output directories under owner-only storage outside Git.

```sh
umask 077
PACKED_SOURCE24="$ARCHIVE" python3 -B -m unittest discover \
  -s finetune/ocr_adapter -p 'test_packed*.py' -v
python3 -B finetune/ocr_adapter/packed_build.py "$ARCHIVE" "$CPU_CODE"
```

The printed SHA-256 of `bundle.json` must equal
`1e56a4e3f2dab572ff76f4c2cc54b5b2d077a1d8822c8398c1170bdac07fab70`.
Set `CPU_PIN` to this reviewed digest. Use the [isolated environment](../finetune/ocr_adapter/INPUT-PREFETCH.md)
without GPU access or network. Mount only this exact tree read-only at
`/code`, the verified printed base snapshot tree at `/lab`, the full
fields11 training and development inputs at `/data`, both read-only,
and a fresh private writable parent at `/out`. Keep all test and Reader
data unmounted. Use the same four CPU threads throughout.

```sh
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
/deps/env/bin/python -B -u /code/finetune/ocr_adapter/packed_run.py cpu \
  --bundle "$CPU_PIN" --lab /lab --data /data --out /out/run
```

Review `inputs.json` independently. Require equal serial and prefetched
orders, input tensor digests and unchanged RNG states. Check all 30,984
training and 1,992 validation visits, the six source manifests, base,
runtime, helper and CPU bundle. The new order must differ from the
historical one. Bind the reviewed file's SHA-256 before continuing.
