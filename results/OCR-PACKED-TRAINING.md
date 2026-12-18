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
composite `source24` tree. Three files come from the historical fields11
trainer at `5237448` and five from the strict experiment at `ea07a6c`.
It verifies the archive marker and eight file digests before making
unique text substitutions in memory. Both training and CPU replay use
[one schedule helper](../finetune/ocr_adapter/packed_schedule.py).
Generated variants disable their standalone training entry points.
Original code, receipt files and order pins are left alone.

On the private workstation, set `ARCHIVE` to a new path for this tree.
Run the commands in Bash at the repository root.
Use fresh output directories under owner-only storage outside Git.

```sh
umask 077
mkdir "$ARCHIVE"
STRICT=ea07a6c9c95d87aba0295e7bfb4365861484e347
FIELDS=5237448d37fd78159b37f1141d74162005fbe8b6
git archive "$STRICT" scripts/bench_ocr.py \
  finetune/ocr_adapter/{train_inputs,projection_reuse,strict_training,compare_reuse}.py | tar -x -C "$ARCHIVE"
git archive "$FIELDS" finetune/ocr_adapter/{adapter,train,compare_inputs}.py | tar -x -C "$ARCHIVE"
printf '%s\n' "$STRICT" > "$ARCHIVE/commit"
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

## Second gate · packed projections

Use `INPUTS` for the private CPU result directory and `INPUT_SHA` for
the independently reviewed digest of its `inputs.json`. Rebuild from
the same archive into a fresh location. The [variant builder](../finetune/ocr_adapter/packed_variant.py)
requires that CPU result to match a fresh derivation of the first
bundle. It embeds the new order, CPU approval, trainer digests and
projection runner digest in the generated files. No runtime assignment
overrides the old pins. Compare the printed digest with an independent
rebuild and use that value as `GPU_PIN`.

```sh
python3 -B finetune/ocr_adapter/packed_build.py "$ARCHIVE" "$GPU_CODE" \
  --cpu "$INPUTS" "$INPUT_SHA"
```

Use a reserved single L40S with [the usual checks](../docs/OCR-BENCH.md),
a fresh network-disabled container and the same pinned PyTorch
2.8.0+cu128, Transformers 5.14.1 and input environment. Mount the new
tree, replacing the CPU code mount at `/code`. Mount `INPUTS` read-only
at `/cpu`. Retain the other read-only mounts. Use a new private writable
parent for every run. Keep all source trees free of bytecode and extra
files. Set the environment before starting Python, including the same
tokenizer parallelism setting as in the CPU audit.

```sh
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUN=/code/finetune/ocr_adapter/packed_run.py
/deps/env/bin/python -B -u "$RUN" audit --bundle "$GPU_PIN" \
  --cpu /cpu --lab /lab --data /data --out /out/run
```

The [runner](../finetune/ocr_adapter/packed_run.py) retains strict Torch
determinism, deterministic cuDNN and the pinned implementation. The
projection audit must check every BF16 feature slice while verifying
frozen vision and projector parameters, zero vision attention dropout,
phase, grid, surface identity and unchanged random states. It writes
aggregate hashes and counts only. A failed gate has no usable packed
receipt. Never run a training comparison on a partial audit.

The following SHA-256s cover compact JSON arrays. The original first
array contains ordered packed phase, image identity and grid hashes
from the reviewed audit. The second reorders those keys by the fixed
permutation and leaves all validation keys in place. These keys bind
the packing, independently of learned features. A fresh projection
audit must still establish byte equality.

| Array | SHA-256 |
| --- | --- |
| Second training visit's batch indices including the tail | `a3f9a249353e601418271e3df37f7907cee91c9b54aa8fa808f359a6ccebeb9a` |
| First 2,063 packed keys | `288d1cf8b31ef71e1588241e2caeeed11939743a7f98337ab591528598d25631` |
| Expected second 2,063 packed keys | `131725aa6eaf11a8ed2b92b60bdbdc02d392f5894badec5fe000e5f9a545d23e` |

Require zero changes and 1,937 training plus 126 validation hits.
That covers 16,488 images and 5,045,841 visual tokens in the second pass.
The exact 10,333,882,368-byte payload is below the 12 GiB cap. Verify
actual available memory including model, workspaces and allocator
headroom before reuse. The audit must retain a valid `strict.json` and
`packed.json`. Review these records and the counts independently before
fixing `PROJECTION_SHA` to the SHA-256 of `audit.json`.

## Paired jobs and comparison

Mount the approved projection result directory read-only at `/audit`.
Use the same GPU, environment and other mounts as the audit for each
job. Run one command per fresh container. Recheck occupancy and lock
each time. Both arms require the same CPU and projection approvals.

```sh
/deps/env/bin/python -B -u "$RUN" control --bundle "$GPU_PIN" \
  --cpu /cpu --projections /audit "$PROJECTION_SHA" \
  --lab /lab --data /data --out /out/run

/deps/env/bin/python -B -u "$RUN" reuse --bundle "$GPU_PIN" \
  --cpu /cpu --projections /audit "$PROJECTION_SHA" \
  --lab /lab --data /data --out /out/run
```

The control runs the complete visual forward at each step. Reuse stores
the first pass in one ephemeral allocation within one frozen parent and
process. The second pass retrieves those features at the original
projection boundary. Image preparation, device transfer, scatter,
attention, position handling, token selection, text-only adapters, optimizer
and validation are unchanged. No feature payload goes to disk.

Use a CPU-only container with just the generated code, the two audits and
the two complete result directories mounted read-only. No model snapshot,
images or labels are required for comparison.

```sh
/deps/env/bin/python -B "$RUN" compare --bundle "$GPU_PIN" \
  --cpu /cpu --projections /audit "$PROJECTION_SHA" \
  --control /control --cached /cached
```

The [additional gate](../finetune/ocr_adapter/packed_gpu.py) checks the
device, bundle, helper and both audit receipts alongside the original
strict checks. Require 3,874 updates, 355,383 supervised tokens per
epoch, 256 blank targets per epoch, identical epoch losses and all
2,506,752 finite FP32 adapter values equal by bytes. Each Safetensors
file is checked against its own digest. Header ordering can change
whole-file hashes. Any discrepancy invalidates a speed claim.

Report training wall time including validation and adapter saving,
excluding initial verification and model loading. Report memory and
each audit time separately, plus the sum of both measured audits and
reuse time for a single new run. The projection audit timer starts
after model loading. Repeat the comparison in reverse order when
possible. Record the exact bundle and review digests. These tests say
nothing about accuracy on a held-out corpus.

## Audit results · 17 December 2026

Both gates passed. Independent reconstructions from the two source
revisions reproduced every file of each generated bundle. The CPU
audit took 321.24 seconds. Serial and prefetched inputs agreed in
order, RNG states and tensor bytes on all 30,984 training and 1,992
development visits. Replaying vision on one L40S took another
587.65 seconds. Every BF16 slice matched. That is 1,937 eligible
training batches and 126 development batches. The 5,045,841 visual
tokens need 10,333,882,368 bytes (9.62 GiB) for storage. Peak allocated
and reserved memory during the audit were 2,500.95 and 4,584 MiB.

An independent shuffle of the earlier audit's **first-pass** batch
identities reproduced the entire new second pass, including its
three short batches. Neither timing includes GPU training. The
908.89 seconds of measured audit work exclude part of process setup.

| Evidence | SHA-256 |
| --- | --- |
| CPU result | `fb722910ace86507db98977a68f59638271a76e0986ce5dcb0fe04fde81db0e8` |
| Order | `429e66cbdd40741a6e85e339cb4b7fbe1c4c69c31b35df179d94d548fab9a37c` |
| Serial and prefetch tensor stream | `5f090e4b582277b26fee0c3b61f020d94baeadfb8331cfee993cbeb3e5c09538` |
| GPU bundle | `88ecb35716f7308f99b9e0027a147ee541b58bf37222df97f9ac0941421b3f3d` |
| Projection audit | `23070621c9423a20d684276d7b159c2753c5a069eca34a5bd3aaed0b8fcf4bf0` |

## Paired training results

**Reusing the frozen visual features increased throughput by 30.6%**
within this schedule. Both orders passed the numerical checks. Across
the two pairs, the pooled rate rose from 28.50 to 37.23 training
examples per second, including development and saving time. The mean
saving was 254.82 seconds per run, or 23.4% of training wall time. A
second job could use the other card on the same host. These are two
within-device pairs, with no claim about concurrent serving.

| Run order | Control seconds | Reuse seconds | Throughput ratio | Peak allocated MiB, control → reuse | Peak reserved MiB, control → reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control then reuse | 1,084.82 | 831.54 | 1.305× | 10,916 → 20,772 | 18,926 → 28,782 |
| Reuse then control | 1,089.16 | 832.81 | 1.308× | 10,916 → 20,772 | 18,930 → 28,782 |

Both reuse processes independently built an ephemeral cache. Each made
2,063 live projection calls and reused 2,063 batches covering 16,488
images. Reuse added 9,856 MiB of peak allocation. The difference between
the 45,458 MiB device capacity and peak Torch reservation was 16,676 MiB.
CUDA and other allocations can consume part of that difference. It is
not a measurement of free memory for a second worker.

The first reuse job plus both audits took **1,740.43 seconds** against
1,084.82 for training alone in the first control. At the measured mean
savings, 908.89 seconds of verification take **four** comparable runs to
recoup. This estimate assumes the same verified inputs, packing, frozen
parent, runtime and device, with the same audit receipts reusable. It
excludes operator time and model startup. Recheck the gates on any change.
Never reuse a projection while updating vision weights.

In both orders and a cross-pair comparison the 3,874 updates, two epochs
of training and validation loss records and all 2,506,752 finite FP32
values in 144 learned tensors agreed. An independent parse of the four
Safetensors files confirmed identical tensor bytes and named shapes.
Only the last reuse file had a different whole-file digest, due to
metadata key order. This establishes equivalence to the packed control
only. The ordinary reshuffle remains a distinct training recipe.

| Evidence | SHA-256 |
| --- | --- |
| Forward comparison | `df5947fefac420d93844c758ccba98d843401215e28ef82fc47f4e0b23b264d3` |
| Reverse comparison | `20d92485d8b2af67de8a14d6549e0e5064d7548c6b35b851f995475c4652c785` |
| Cross comparison | `4e66aae9865bfe046c53ea9eb81e4b725305fe27438941431d4a1818196bd3bb` |
| Independent file audit | `8b041d04a253816a590b84fd085a4e9a0a366e4c07ea278b30c3b092653257b3` |
| Shared tensor data | `3994f5e0c4c73858dc11ec69d3a850a09118769fea9bec5cc3566507c74e19d2` |
| Both controls and first reuse | `54c3fe729e66ba742d3ea7cab00d3044ca1c080401d26265a9c79abf3ee5c863` |
| Second reuse | `141481d18f28597afcbdb5219c2b450080d1457b010626e6fa1ee5a143a6b0cd` |
