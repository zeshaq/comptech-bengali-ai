# BPS2025 handwriting adapter experiment

Test whether an optional specialist can reduce invented text on short digit
and glyph lines while keeping the published v1 snapshot immutable. This is
an offline experiment. No automatic routing, weight publication or Reader
release. The base and v1 revisions and inference runtime are in
[OCR-BENCH](../../docs/OCR-BENCH.md).

## Fixed protocol

Use the existing BPS2025 render split from
[build_bps_lines.py](../v2/build_bps_lines.py). Group by the renderer's
sheet ID as a proxy for writer. IDs divisible by five remain test-only.
Of the other IDs, set aside those ending in 1 for development.
The [glyph audit](../../results/BPS-GLYPH-AUDIT.md) excludes the
53 lines from four compromised training sheets. Use the resulting
3,044 training examples, 401 development examples and 500 test examples.
The 222 'digits' rows count only the digit-generator bucket.
Mixed generation can also yield entirely numeric lines. These lines are
composites of handwriting samples. They do not establish field accuracy on
real forms. No private documents, BanglaWriting or Reader examples enter
the training run.

Start with v1. Freeze all original parameters. Apply rank 16 attention
LoRA with scaling 2 to the 18 text layers. Supervise the reference tokens
and EOS only. Use 2 epochs, batch 8, AdamW with weight decay 0.01 and
gradient norm cap 1, cosine learning rate from 0.0002 with 30-step warmup,
seed 1217. Report both development losses. Use the final epoch without
checkpoint search. Save only adapter tensors, then merge into a disposable
BF16 model for measurement. Roll back by starting a clean v1 process.

The historical specialist trial compared base, v1 and adapted v1 on all 500 BPS test lines and all 955
BN-HTRd page-held-out lines with the same greedy settings and batch 8.
Use the BN set as an interference check. Writer folders can occur on both
sides. Report character and grapheme errors, normalized line matches,
conjunct recall, blank and truncated lines, and low character overlap
(nonempty output with multiset intersection below 30% of the longer
non-space length, as in v2). This proxy cannot detect all hallucinations.
Resample paired pages or BPS sheet IDs 2,000 times for descriptive 95%
percentile intervals on the pooled grapheme error difference. Do not use
these results to optimize settings or infer production safety.

## Reproduce

Run from the source root. Use the prepared project data directory on
private storage. Keep all outputs outside Git. The staging step checks
the BN training and validation inventory, page split, duplicate IDs and
exact file byte hashes. Re-encoded images and similar handwriting are
not detected by byte comparison. Only training and development manifests
contain reference text. Use fresh directories.

```sh
umask 077
python3 -B finetune/bps_integrity.py "$DATA_ROOT"
python3 finetune/ocr_adapter/prepare.py "$DATA_ROOT" "$STAGE"
```

Use the network-disabled container and GPU lock in OCR-BENCH. Mount
`scripts/bench_ocr.py`, `finetune/bps_integrity.py` and this directory in their repository layout under
`/code` read-only. Expose only the train and dev subdirectories at
`/data/train` and `/data/dev` during training, v1 at the verified lab path,
the pinned environment at `/deps`, and a new writable `/out`. Run each
command separately with a fresh output directory. The unit test uses CPU.

```sh
/deps/env/bin/python /code/finetune/ocr_adapter/test_adapter.py
/deps/env/bin/python -u /code/finetune/ocr_adapter/train.py --lab /lab --data /data --out /out/run
```

For each of `bn` and `bps`, mount only that input folder at `/data`,
the appropriate models, and the successful training run read-only at
`/adapter` for adapted inference. Use each original model with
`/code/scripts/bench_ocr.py --model base` or `--model v1` plus the same
input, output, lab and batch arguments as below.

```sh
/deps/env/bin/python -u /code/finetune/ocr_adapter/predict.py --adapter /adapter \
    --lab /lab --input /data --out /out/run --batch-size 8
```

Bring completed run directories to the private scoring machine. Pass the
original reference directories and the corresponding runs. The first
run provides the paired control.

```sh
python3 finetune/ocr_adapter/score.py "$DATA_ROOT/hwtestset" "$BN_V1" "$BN_BASE" "$BN_ADAPTED"
python3 finetune/ocr_adapter/score.py "$DATA_ROOT/testsets/bps_lines" "$BPS_V1" "$BPS_BASE" "$BPS_ADAPTED"
```

## Sources

Md Monir Ahammod Bin Atique, [BPS2025 v3](https://doi.org/10.17632/mt6jfkxprj.3)
(glyphs composited into lines) and Md Ataur Rahman et al.,
[BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) (selected line crops),
Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Keep the project archives and the resulting adapter private. The v1
checkpoint carries CC BY-SA 4.0 and an upstream Apache notice.

## Development with verified page crops and empty answers

The [crop audit](../../results/BN-CROP-AUDIT.md) found a page shift in
the historical archive. The first mixed adapter at `fdbd5cd` included
seven misassigned rows. Four of them came from a reserved page. Keep
the historical measurements separate. Current training rejects that
manifest. Starting from v1 also inherits its prior exposure. Use the
printed base to avoid initializing from that fine-tune.

Keep the first two-epoch specialist and every historical test result fixed.
This follow-up starts again from v1. It does not read the Reader images,
the BPS test, the BN test, the printed test or the 16 frozen negative probes.
Use the BPS training and development manifests above and prepare two more
directories separately. Paper rendering used Pillow 10.2.0.

```sh
python3 finetune/ocr_adapter/rehearsal.py "$DATA_ROOT/finetune" "$STAGE/rehearsal"
python3 finetune/ocr_adapter/paper.py "$STAGE/paper"
```

Add read-only mounts for these two directories at `/data/rehearsal` and
`/data/paper`, leaving test splits unmounted. Pass `--rehearsal` to
`train.py`. It checks the pinned manifests, image hashes, train/dev writer
IDs and an actual mixed batch against the inference prefix. Use a fresh
output. No resume or changes to a running job.

The mix adds 1,549 sampled lines from the 11,936 verified training crops
and 512 invented controls (empty backgrounds, horizontal rules, edge
shadows and scattered dots). Only those controls have an empty label.
They supervise one end-of-sequence token each. This changes the volume
and schedule to 1,278 updates over 5,105 examples for two epochs. It cannot
isolate the effects of replay, empty answers and additional steps.

Use only development splits to compare unmodified v1, the first specialist
and this follow-up with batch 8. Measure all 401 BPS development lines,
499 verified BN validation lines, 96 fresh paper controls and 128 printed
development images. Count empty answers on real text as omissions. Count
nonempty answers on paper separately. A control contains no true text, so
do not assign it a grapheme error rate. Do not select a release from these
measurements. Changes in the prompts or models require a fresh independent
test before a release decision.

Run the two development inference commands from above (stock v1 and
`predict.py` with each completed adapter directory) with batch 8 and
`/data` pointing in turn to each eligible folder. Use
`$STAGE/dev`, `$STAGE/rehearsal/val`, `$STAGE/paper/dev` and the original
printed development folder from OCR-BENCH. Keep all predictions private.
Use this command for each folder with the matching outputs.

```sh
python3 finetune/ocr_adapter/development.py "$INPUT" "$V1_RUN" "$FIRST_RUN" "$MIXED_RUN"
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_score.py
```

The scoring commands require the exact reference manifests from the
project data revision. Changing a label, writer or bucket invalidates the
pin even if the image bytes are unchanged. A digest check guards against
accidental changes. It does not authenticate a report from an untrusted host.

## Paired initialization study

Use `--model base` and `--model v1` in separate runs of `train.py --rehearsal`.
Use the same choice with `predict.py`. The revision inside each adapter
must match the parent. The two starting points have different histories.
Only the printed base bypasses the known misplaced v1 supervision.

First use the verified 1,549-line sample. Then use a fresh directory and
add `--full` to both `rehearsal.py` and `train.py --rehearsal` to use all
11,936 verified BN training lines. This changes the mix and update count.
The full run has 15,492 examples and 3,874 updates.
Keep BPS and empty controls fixed, with the same AdamW schedule, rank, seed,
batch size, two epochs and final checkpoint. The four starting-point and
sample-size combinations are development experiments. Use the same four
development manifests above and include the two unmodified parents.
Keep all test splits unmounted, including Bongabdo and BanglaLekha.

## Fixed-size printed field comparison

The [matched development controls](../../results/OCR-FIELD-CONTRAST.md)
show that an empty answer can suppress short text as well as invented
readings. Compare the same two parents and both BN training sizes with
and without `--fields`. Evaluate every final checkpoint on the same
development sets. The primary question is whether small printed fields
are omitted less often. Also check false readings on blank paper, exact
reading of faint and ordinary fields, digit errors on the longer printed
set and changes to the BPS and BN handwriting scores.

Keep the number, order, canvas dimensions and kind of paper backgrounds
unchanged. In each of four kinds, retain 64 blanks and add a short printed
field on the other 64. Use two copies of each combination of font,
size (18, 22, 32 or 38 px) and opacity (70, 112, 192 or 248 out of 255).
The [generator](fields.py) uses the bundled Hind Siliguri and Noto Serif
Bengali [fonts](../../eval/fonts/FONT-LICENCES.md), synthetic words and
Bengali digits, including leading zeroes. It reads only the original
training backgrounds. Preserve the original 96 empty development controls.
No field or page from Reader enters the generator. The generated strings overlap seven distinct one-digit
and three distinct three-digit targets in the retained BPS training pool
and two one-digit development targets. The matched printed fields and
128 longer printed development lines have no whole-string overlap.

```sh
python3 -B finetune/ocr_adapter/fields.py "$STAGE/paper/train" "$FRESH_FIELDS"
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_fields.py
```

For this arm, bind the fresh output at `/data/paper/train` and the original
paper development folder at `/data/paper/dev`, both read-only. Pass
`--fields --rehearsal` to the trainer. The source SHA-256, both target
types and the inference prefix are checked. Use the same seed, batch
size, number of steps and learning-rate schedule as the matched blank
experiment. This intervention both adds short positive targets and halves
the blank count. It changes the supervised token count and loss weights.
It does not isolate the effects of contrast, font, size or blank frequency.

Reserve the [BanglaLekha source](../../results/BANGLALEKHA-NUMERALS.md)
for a separate assessment. Freeze the two original parents and all four
full-training variants (with and without printed fields) before scoring
additional forms, irrespective of development performance. Keep those
forms out of prompt, recipe and checkpoint selection.

## Adapting visual attention

The two parents have different supervision histories. Test whether
allowing a small number of vision layers to adapt improves handwriting
from the printed base while bypassing the previous v1 fine-tune.
Compare against the text-attention experiment at `71cd1bb`, using the
same 3,044 BPS training composites, BN sample or full inventory and
512 blank controls. Omit the printed-field intervention in this
comparison. Use the same two epochs, learning-rate schedule, batch
order, seed, rank, scaling and optimizer on one isolated L40S.
Inspect the smaller run's peak memory before using the full inventory.
Use development scores only. Exclude this later extension from the frozen
six-model BanglaLekha study.

Add `--vision-tail` to `train.py --model base --rehearsal`. It adds rank-16
updates to Q, K, V and output projections of the last four of 27 visual
attention blocks. The text updates are initialized first in their original
order. The visual path adds 589,824 parameters for 3,096,576 trainable
parameters in total. Keep the earlier vision blocks, feed-forward layers,
biases, patch merger and original weights frozen. Reject missing, zero or
nonfinite gradients on any new up projection at the first step. A separate
`ocr-lora-vision4-1` file format and training flag must agree before a
merge. A disposable fresh parent remains the rollback path.

At evaluation use the same `predict.py` as the trainer revision with
`--model base`. Report BN development grapheme error on the 499 verified
lines and on the subset with no identical full-training wording. Track
BPS errors, longer printed lines, blank controls and short fields as
interference checks. Include empty and truncated answers in every rate.
