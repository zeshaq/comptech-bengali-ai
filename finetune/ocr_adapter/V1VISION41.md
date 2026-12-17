# v1vision41 · full development comparison

Does jointly adapting the last four vision attention blocks and all 18
language attention blocks help over the earlier language-only model?
The primary pair is `text_vs_vision`. Report both comparisons to stock,
including regressions. Use only the final update of each full run. This
is a development comparison with one training run per adaptation recipe.
Additional trainable capacity, different random-number consumption and
default nondeterministic Torch execution limit causal interpretation.

| Arm | v1 evidence | Trainable FP32 parameters |
| --- | --- | ---: |
| stock | `verify08-v1-stock` | 0 |
| text | `paired10-v1-full` | 2,506,752 |
| vision | `v1vision41-full` | 3,096,576 |

Use [the isolated lab procedure](../../docs/OCR-BENCH.md) and the same
L40S as [strength37](STRENGTH37.md). Keep the trainer, merge code, parent
and data mounts read-only. Run the `ce09eec` sources, with the extra four
vision blocks enabled only in the new model.

```sh
python3 -B train.py --model v1 --vision-tail --rehearsal --full \
  --lab /lab --data /data --out /out/run
# Independently record both digests on the trusted training host.
sha256sum /out/run/{training.json,adapter.safetensors}
```

The two full runs use the same ordered BPS, verified BN and blank-paper
manifests, seed 1217, Python epoch shuffles, rank 16, AdamW with peak
learning rate 0.0002, 30-step warmup and cosine decay. Require two
epochs over 15,492 rows at batch eight, 3,874 optimizer steps and
354,671 supervised tokens per epoch, including 512 blank EOS targets.
The trainer checks vision gradients on the first step. The recorded
source and configuration establish the intended schedule. They do not
provide an observed per-batch order or gradient trace.

Use the `ce09eec` [predictor](predict.py) for each fresh process with
the same v1 snapshot, full merged adapter, batch eight, BF16, SDPA,
ordinary dynamic cache, unchanged `OCR:` prompt, seed 42 and greedy
256-token cap. Keep raw outputs, inputs and adapter files private.
Use the five original development manifests exactly as in strength37.

```sh
python3 -B predict.py --model v1 --batch-size 8 --adapter /adapter \
  --lab /lab --input /input --out /out/run
```

## CPU verification

Retain the training report as `results/v1vision41-full-train.json` and
all three benchmark outputs per arm under `results/ARM-SPLIT/`, with
the prefixes above and `bn`, `bps`, `print`, `paper`, `contrast` as splits.
Check all transferred digests separately with the trusted host. Supply
the independent adapter digest as `HOST_SHA`. The scoring workstation
does not open model weights. Preserve the original text report and all
30 archival run files. The [verifier](score_v1_vision.py) binds their
joint digest and strength37's ten historical endpoint prediction digests.
The older verifier's vision-parent restriction remains in place.

```bash
# From the private lab directory with the reviewed checkout at REPO
umask 077
DIR="$REPO/finetune/ocr_adapter"
S="$DIR/score_v1_vision.py"
python3 -B -m unittest discover -s "$DIR" -p test_score_v1_vision.py
paths=(--bn-small verified-small/train --bn-full verified-full/train
       --bn verified-full/val --bps inputs/dev --paper paper/dev
       --print "$HOME/bangla-ocr-20261217/lines-dev")
python3 -B "$S" results --verify-controls "${paths[@]}"
python3 -B "$S" results --verify-training --adapter-sha "$HOST_SHA"
python3 -B "$S" results --adapter-sha "$HOST_SHA" "${paths[@]}" > scores/v1vision41.json
```

## Outcomes and limits

Reuse [default35](DEFAULT35.md) definitions, reference normalization and
paired outcomes on all 1,316 inputs. In paired positive edits, `control`
means left, `clean` means right and positive deltas mean more errors.
Require uncapped output for all successes, including empty blanks.
Keep capped answers in edit totals and report cap counts. The separate
`legacy` arm counts retain historical definitions that can credit a
matching truncated answer.

* Report 499 BN lines, pooled and by four folders in first-appearance
  order. Also show normalized wording shared with small training (23),
  shared only with full training (31) and found in neither (445).
  Folder IDs stay private. Resample whole folders or BPS sheets jointly
  across arms for 2,000 descriptive GER changes using seed 1217.
* Keep the 401 BPS composites separate from 128 printed lines. Report
  ordered decimal values and digit script, including leading zeros.
  Digit success ignores separators. Full exactness covers the whole line.
* Report abstentions and false readings on 96 blank sheets separately
  from 48 matched groups of four printed field views. Count the four
  conditions separately and the number of groups passing all four.

Shared wording and repeated development exposure limit generalization.
Prior training of the parent remains unknown. No held-out quality,
service readiness or product confidence follows from this comparison.
