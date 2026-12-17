# Offline printed word boundary comparison

Keep the recognizer, learned cut model, zero logit threshold and CTC decoding
from [syllable-27](OBSERVATIONS.md) fixed. Change only how the foreground
mask and candidate whitespace are presented to those models. The four
modes are prespecified, with `both` the primary candidate against
`original`. Compare all four on the same anonymous images in the same
order. Report the controls even if a different mode scores higher.

| Mode | Original-frame foreground | Classifier view |
| --- | --- | --- |
| `original` | Original | Original |
| `mask` | Adaptive | Original |
| `gap` | Original | Adapted whitespace |
| `both` | Adaptive | Adapted whitespace |

## How the alternatives work

[AdaptiveLine](adaptive_ink.py) retains coherent, high-contrast training
masks. For faint marks, it estimates paper with the darker of the row
and column 90th percentiles. It estimates noise from median horizontal
absolute differences. Require a residual above that noise floor and at
least half the robust local foreground level. Reject dots lacking two
neighbours, weak flat surfaces and marks supported only on long rails.
An accepted mask must contain a filled 2 × 2 block and enough strokes
in both axes. Small thin glyphs, dense dark patterns and uneven surfaces
can still be missed or confused with writing.

Every candidate is a real empty column interval between foreground runs.
A narrow space flanked by two long uninterrupted spans, a compact mixed
line with one long span, or a prominent local space in separated lettering
can be shown to the classifier at one third of the ink height, rounded
up. The two flanks move apart only on its temporary two-height canvas.
The scalar width input reflects that same view. All reported gaps use
original pixels. No cut through joined ink is possible. Wider views can
also split one word at an internal letter or punctuation gap.

The original learned classifier still decides every cut. Half-open boxes
enclose actual mask pixels. The original grayscale crop goes through the
unchanged word normalizer and recognizer, including any empty transcripts.
No dictionary, page metadata, language correction, threshold fitting to
held-out labels or reference boxes enter prediction.

## Engineering checks

The original [training split](TRAINING.md) was used to inspect gap sizes,
check stroke rules and simulate compressed whitespace. No development
or evaluation examples informed these rules. On its 33,792 lines, all
33,792 masks matched the original exactly, including 1,024 blanks.
The alternative changed 651 classifier views on 604 lines. Training
boxes identified 350 of 43,008 interword gaps and 301 of 266,739
intraword gaps among the changed views. These are input changes before
classification. They cannot establish an accuracy gain.

Run the synthetic tests from the repository root. The hook fixture uses
artificial Torch logits on CPU. Mask tests use NumPy and Pillow, with the
repository Noto font for the Bengali raster check.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python3 -B -m unittest discover \
  -s finetune/printed_words -p test_adaptive_ink.py -v
```

## Isolated inference

Use the same private, network-disabled mounts, checkpoint triplet and
single reserved L40S as the [original collector](OBSERVATIONS.md). Freeze
the six scripts and the input manifest before execution. Only blind
inputs belong in the container. Use one fresh output per mode.

```sh
umask 077
mkdir -m 700 "$BUNDLE"
for name in observe_adaptive adaptive_ink observe_confidence read_scratch scratch_net ink
do
  cp "finetune/printed_words/$name.py" "$BUNDLE/"
done
(cd "$BUNDLE" && sha256sum *.py)
```

With the selected mode in `MODE` and the reviewed manifest SHA-256 in
`INPUT_SHA`, run the following command inside that container.

```sh
python3 -B /code/observe_adaptive.py \
  --model /model --input /input --out /out/run --tag syllable-27-adaptive \
  --batch 32 --mode "$MODE" --input-sha256 "$INPUT_SHA" \
  --model-sha256 ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2
```

The observer uses the original loader, predictor, temporary logit hook,
row encoding and projection hash. It checks the original collector,
model configuration and training hashes plus the adaptive mask script.
The summary records all six script digests, mode, mask and gap flags,
input digest, batch settings, observation and prediction hashes, timing
and peak allocator statistics. Timing includes reading and segmentation.
Compare the original mode to a separately trusted original collector
replay when available. Keep all observations and private identities
outside Git.

## Verification and reporting

On the scoring machine verify each summary against the reviewed bundle,
model, input, mode and device settings. Recompute both file and projection
digests and check every observation against its ordered blind identity.
Use strict JSON parsing and `adaptive_ink.measured(raw_png, item, obs, mode)`
for each row. This reconstructs the mask, gaps, inclusive cut decisions
and boxes. It cannot authenticate predicted text or logits. Authenticate
the run independently before scoring. Preserve historical verifiers and
their original mask contract.

Use text-blind one-to-one IoU matching, exact words and exact ordered
lines, extras and misses, digit and script errors and blank hallucinations.
Report clean, faint and tight spacing separately, pairing comparisons by
source family. Keep duplicate occurrences clustered. The CTC probability
is conditional on the proposed crop. Cut logits describe the possibly
modified classifier view. Neither gives joint correctness. The original
confidence fit and its validation do not apply to these changes. A new
fit and independent untouched validation would be required for calibrated
word or whole-line estimates. There is no Reader or Gateway exchange here.
