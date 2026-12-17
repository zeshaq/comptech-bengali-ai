# Development comparison of default and strict training

The [input timing study](../../results/OCR-INPUT-PREFETCH.md) found different
FP32 adapter tensors after two default Torch runs. Two strict runs produced
identical tensors, with different Safetensors file hashes. This protocol
checks whether those differences survive the BF16 merge and appear in
**decoded observations**. It cannot identify the numerical source of any
individual error. Never select a checkpoint or tune a prompt from this run.

## Frozen comparisons

All four runs used the printed base, the same full `fields11` data, seed,
two-epoch order, batch size and final update. There is one training run per
cell. Refer to the [scorer](score_default35.py) for all four adapter pins and
six report digests, fixed before reading predictions.

| Role | Training policy | Input path | Training evidence under `results/` |
| --- | --- | --- | --- |
| `serial` | Default | Serial | `fields11-base-full-train.json` |
| `prefetch` | Default | One ahead | `prefetch11-base-full-train.json` |
| `sserial` | Strict | Serial | `strict24-serial/{training,strict}.json` |
| `sprefetch` | Strict | One ahead | `strict24-prefetch/{training,strict}.json` |

* Compare `serial` to `prefetch` and `sserial` to `sprefetch` first.
  The latter checks repeatability after merging equal tensors. Retain
  any discrepancy as a finding.
* Compare `serial` to `sserial` and `prefetch` to `sprefetch` at the same
  input setting. Also return both crossed contrasts for completeness.
  These are descriptive observations, with shared training data and
  development images. They cannot isolate a causal effect of CPU overlap.

## Launch and evidence

Independently hash the four adapter files and compare with the training
pins. Use the archived `5237448` source11 inference files. Their SHA-256s are

| File | SHA-256 |
| --- | --- |
| `finetune/ocr_adapter/predict.py` | `a508bcc6d629051e2f57ef4ac2d6831cc5204b66a770a15c4fe7ee569326d705` |
| `finetune/ocr_adapter/adapter.py` | `ecbb8a5b49bf1d3e00d69c3981740cc285c2b6eadaa4660770f243cf4d7c496b` |
| `scripts/bench_ocr.py` | `dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7` |

The original inference summary records the benchmark and merged adapter
digests. Verify the wrapper and merge implementation separately before
launch. Use the same reserved L40S as training in fresh network-disabled
processes under the [lab procedure](../../docs/OCR-BENCH.md). Use
`predict.py --model base --batch-size 8`, ordinary BF16 greedy decoding,
the unchanged `OCR:` prompt and 256-token limit. Keep inference settings
identical across roles. Strictness refers to training.

For each role retain three inference files in each private
`results/default35-ROLE-SPLIT/` directory. The splits are `bn` (499 verified
development lines), `bps` (401 composites), `print` (128 lines), `paper`
(96 blanks) and `contrast` (48 invented groups of four). Each role sees
the same 1,316 inputs in the exact original order within each split.
Pass only development inputs. Keep all references, wording pools, prediction
files and image or writer identities private.

## CPU verification

Run from the private lab directory with `REPO` set to the frozen checkout.
Use Python 3.12, Pillow 10.2 and RAQM for the original field rendering.
The first command reads only the six training records and scoring code.
The full comparison checks them again. It pins the original 11 scoring
helpers at `3ddc889` by hashing the sorted JSON map of module names to
file digests. Its result also records the scorer digest.

```sh
umask 077
S="$REPO/finetune/ocr_adapter/score_default35.py"
python3 -B "$S" results --verify-training
python3 -B "$S" results --bn-small verified-small/train --bn-full verified-full/train \
  --bn verified-full/val --bps inputs/dev --print "$HOME/bangla-ocr-20261217/lines-dev" \
  --paper paper/dev > scores/default35.json
python3 -B -m unittest discover -s "$REPO/finetune/ocr_adapter" -p test_score_default35.py
```

The [study verifier](study.py) checks each inference run against the frozen
parent, adapter, device, manifest, token counts, runtime, batches and
generation settings. Rebuild the 192 anonymous contrast identities using
the original renderer. Also check the two training wording pools for the
BN development slices. The [paired scorer](score_training_marks.py)
checks ordered identities and prompt lengths, computes grapheme edits and
resamples whole BPS sheets for the descriptive GER change interval. Compare
the recorded hashes for all 60 inference files with the trusted transfer.
Self-consistent local files cannot authenticate the originating host.

## Reading the aggregate JSON

* `arms[role][split].legacy` preserves the [field study](STUDY.md) counts
  for continuity. The primary comparisons are in
  `paired[left_vs_right][split]`. They require uncapped responses for
  correctness, including blank abstentions and digit successes.
* `same_prediction_bytes` compares the complete prediction files.
  `changed` counts altered raw text, trimmed text, normalized text, token
  length and cap status. `observable` counts the union of raw, length or
  cap changes. Different token IDs can decode identically. Token IDs and
  logits were never recorded. `raw_changed_same_normalized` keeps formatting
  changes visible. BN and BPS use the existing handwriting normalization,
  while printed comparisons normalize NFC, spacing and danda.
* `outcomes` separates positive lines, blank controls and digit-bearing
  references. The five exclusive counts are both right, gained, lost,
  both wrong with the same answer and both wrong with different answers.
  Compare normalized text for line outcomes and ordered numeric sequences
  for digit outcomes. `events` records the eligible denominator, left and
  right counts, additions and removals for each indicator. Negative events
  include omissions, nonempty blanks, caps and invented digits. For
  handwriting also count nonempty responses below 30% character-multiset
  overlap. This is a diagnostic proxy. Keep EOS-only blanks separate
  from whitespace-only and normalized empty responses.
* Compare digits one at a time, retaining order and leading zeros. A
  script-only digit change preserves all numeric values. The leading-zero
  diagnostic checks whether exactly the first zero is missing from a
  multi-digit sequence. These digit checks ignore non-digits. Full field
  correctness requires the whole normalized string.
* `contrast.by_mode` separates blank, normal, faint and small readings.
  `contrast.matched.all_four` requires success on all four views. For
  failed groups, same and different refer to the pattern of successes.
  The two `both_normal_exact` comparisons restrict faint and small
  readings to groups with a correct normal answer in both runs.
  Do not treat the four views as independent samples.

This assessment uses previously seen development probes. It has no
held-out quality, deployment, Gateway or Reader implications.
