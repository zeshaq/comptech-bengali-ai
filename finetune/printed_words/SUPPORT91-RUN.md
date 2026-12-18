# Reproducing the whole-line numeric risk study

Use the [plan](SUPPORT91.md), [panel recipe](PANEL91.md) and the
scoring program at `d006830`. Keep all images, model files,
row-level evidence and results in private, owner-only directories
outside any repository. A fresh run creates its own receipts because
timings are part of the evidence. Never overwrite an earlier run.

## Inputs, arithmetic and ordering

The independent lab build used Python hash seed 9103 and matched
both builds at seeds 7163 and 2917. The three [panel receipts](PANEL91.md)
and their anonymous manifests are pinned in the study program.
Only train has target maps. Preprocessing takes the maximum of the
original raster as paper and divides the difference by the range
or 16, whichever is larger. Round half up to the nearest 8-bit value,
then resize. Map labels directly from the half-open source geometry.

Use the panel Python environment for the array builder and study
driver. For training and both readers use the separate CPU environment
with PyTorch 2.6.0+cu124 and safetensors. Keep CUDA invisible. Use
four physical cores per process, four intra-op threads, one inter-op
thread and one OpenBLAS thread. The convolutional stem uses channels
last. The two independent models have 37,403 parameters apiece.
Each trained seed reshuffles from the same ordered roster with
one persistent generator. Training, calibration and development
use complete batches of 64, with 336 steps per training epoch or
168 inference batches. No padding or partial final batch.

A separate implementation reproduced all initialization tensors,
checked the analytical gradients and optimizer step and verified every
scheduled index and learning rate on invented data. Its arithmetic
checks cover all 256 grayscale ranges and all 2,045 legal widths.
Changing the batch size changed a blank input's initial FP32 logits
by up to 0.00183. The specified batch of 64 repeated exactly on the
invented inputs. Keep the numerical settings with the model.

## Risk features

The [frozen code](../../eval/print_support91_features.py) defines 47
OCR terms. An empty list keeps the contrast and zeroes the other
original line terms. It has separate indicators for no regions and
no numeric regions. A numeric span covers a whole word containing
at least one Unicode decimal character. Its initial-zero feature
counts a literal first 0 or ০ even on a one-character token. This
feature differs from the reference strata for leading zeroes.
Margins on both sides of a numeric region and all suppressed gaps
inside it retain their minimum distances from the cut threshold.
The final predictors receive no IDs or source dimensions. Aggregate
horizontal coverage uses the width as its denominator.

Visual has the same terms plus 41 measurements of the independent
maps. Compare occupancy and edges with the union of emitted spans.
Use 0.5 to form connected runs. The unmatched edge regions and
weakest local peaks allow two bins on either side. Absolute
discrepancy uses no slack. Subtract the emitted numeric word count
from each edge mass. If two starts coincide within one bin, their
target is one and the reference for this difference is two. Record
these collisions. An independent test checked all 88 inputs, including
these edge cases. Neither hand thresholds nor feature construction
use calibration or development errors.

## Execution

Run from the repository root. Use the pinned image environment for
`python3` and a separate, absolute `CPU` interpreter with its own
packages. Remove any image-environment overrides for that interpreter.
The original archive paths are relative to the private lab directory
`L`. The study also requires the archived reader models and the
spacing lock. Create `$L/support91` with mode 0700 and use the
generator's new path `$L/panel91`. Prepare the training split with
both its input and its panel digest. For fit and dev omit the panel
argument and use only the respective blind manifest digest.

```sh
umask 077
R="$L/support91"
S=finetune/printed_words
python3 -B -m eval.print_support91_prepare train "$L/panel91/train/inputs" \
  "$TRAIN_INPUT" "$R/arrays-train" --panel "$TRAIN_PANEL"
env -u PYTHONPATH "$CPU" -B "$S/train_support91.py" \
  "$R/arrays-train" "$TRAIN" "$SEED" "$R/train-$SEED"
```

Run the two fits separately at seeds 9101 and 9102. `TRAIN` denotes
the array receipt. Record the two printed fit receipts as `A` and
`B` in seed order. In each anonymous stage use the following with
`K` set to fit or dev. `ARRAYS` denotes its array receipt.

```sh
python3 -B -m eval.print_support91_prepare "$K" "$L/panel91/$K/inputs" \
  "$INPUT" "$R/arrays-$K"
env -u PYTHONPATH "$CPU" -B "$S/read_support91.py" \
  --parent "$L/printed-scratch01/syllable-27" --weights "$L/results/cut36-narrow" \
  --varied "$L/results/spacing59-varied" --model "$L/numbers42/mixed-1217" \
  --history "$L/spacing59.lock" --data "$L/panel91/$K/inputs" --pin "$INPUT" \
  --out "$R/reader-$K"
sha256sum "$R/reader-$K/summary.json"
env -u PYTHONPATH "$CPU" -B "$S/emit_support91.py" "$K" "$R/arrays-$K" \
  "$ARRAYS" "$TRAIN" --models "$R/train-9101" "$R/train-9102" \
  --pins "$A" "$B" --out "$R/maps-$K"
```

The [study driver](../../eval/print_support91_study.py) uses a source
digest of `0b70c8862beee724a550b692659d5cbdda6522b6f3224506165f2dbccb03a991`.
Supply it as `CODE`. The fit command uses only fit receipts. Freeze
its output `HEADS` before any dev observation. Repeat the anonymous
steps with dev and the same fits. The refer command uses only dev
receipts and the frozen heads. Capture its output as `DECISIONS`.

```sh
common=("$L" --source "$CODE" --train "$TRAIN" --models "$A" "$B")
python3 -B -m eval.print_support91_study fit "${common[@]}" \
  --arrays "$FIT_ARRAYS" --maps "$FIT_MAPS" --reader "$FIT_READER"
python3 -B -m eval.print_support91_study refer "${common[@]}" \
  --arrays "$DEV_ARRAYS" --maps "$DEV_MAPS" --reader "$DEV_READER" --heads "$HEADS"
python3 -B -m eval.print_support91_study score "${common[@]}" \
  --heads "$HEADS" --decisions "$DECISIONS"
```

The score step reproduces the two regressions and every decision
before calling the development panel loader. Keep the primary
endpoint, both signs of change and all secondary safeguards together.
