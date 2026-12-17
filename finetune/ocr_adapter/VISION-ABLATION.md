# Which branches of the joint vision12 adapter affect the printed parent?

This offline comparison isolates inference effects inside the existing
[full joint adapter](../../results/OCR-VISION-TRAINING.md). Its text and
visual updates were learned together. The text branch alone answers a
different question from training a fresh text-only LoRA. Use no new
training, checkpoint selection, decoding changes or held-out tests.

| Branch | Text attention, all 18 blocks | Visual attention, last 4 of 27 blocks |
| --- | --- | --- |
| `none` | Original | Original |
| `text` | Joint update | Original |
| `visual` | Original | Joint update |
| `full` | Joint update | Joint update |

## Before inference

The [runner](vision_ablation.py) takes an original read-only directory
containing `training.json` and `adapter.safetensors`. Its CPU lock checks
the complete file and all 176 FP32 tensors for name, shape, finite entries,
contiguous offsets and SHA-256. Text contributes 144 tensors and 2,506,752
parameters. Visual contributes 32 tensors and 589,824 parameters.
Both use rank 16. Preserve the exact lock bytes, including the newline.

| Artifact | SHA-256 |
| --- | --- |
| Training report | `68df1e0e340494a9ad0e918a2381ff4b6bfc539d64aa03f618bf377991e8c801` |
| Joint LoRA | `fd517ae9645b6ad899aebee740811ad5936228823f6391e6f8655287cab534fe` |
| CPU lock | `3b7f04c11f73c401c007854faa2788aac48b8221a60b38bffc0f49a2b70f704c` |
| Runner at `163c22d` | `a95eca8d2e8420849d3906028ba369bce4ff36ad56824124d4c535973b4197f8` |
| `adapter.py` | `7dbeb29802d3e68345a18f59c663e966a4a3106d125180be8ade765997867def` |
| `scripts/bench_ocr.py` | `dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7` |
| Transformers modeling source | `29bc56d41c1741b79eb6b004587a6730ec9c1ffef0e6b651976e5fb0312b7467` |

Keep the lock and results outside Git. Use a fresh private path for each
run. Generate the lock once on the machine with the original adapter and
transfer only that lock to the scoring machine for review.

```sh
umask 077
python3 -B "$REPO/finetune/ocr_adapter/vision_ablation.py" lock \
  --adapter "$ADAPTER" > results/branch36-lock.json
sha256sum results/branch36-lock.json
```

The scoring machine requires the reviewed lock, the original
`results/vision12-base-full-train.json` and the ten historical summaries
in `results/{verify08-base-stock,vision12-base-full}-{split}/summary.json`.
The historical prediction file hashes were obtained with `sha256sum`
before the comparison. No historical prediction text enters the scorer.

```sh
LOCK=3b7f04c11f73c401c007854faa2788aac48b8221a60b38bffc0f49a2b70f704c
S="$REPO/finetune/ocr_adapter/score_vision_ablation.py"
python3 -B "$S" results --lock-sha256 "$LOCK" --verify-lock
```

## Per-run checks

Use one fresh, network-disabled process per arm and split under the
[lab controls](../../docs/OCR-BENCH.md), exposing only the training GPU.
Keep the three code files in their repository layout, mounted read-only.
Mount the verified parent, adapter and one development input read-only.
Use the original base revision `1429249a4aff1455812af052e58701cf2462684c`,
ordinary cache, BF16, SDPA, greedy `OCR:`, 256-token limit, seed 42 and
batch eight. The five [development splits](DEFAULT35.md) are `bn` (499),
`bps` (401), `print` (128), `paper` (96) and `contrast` (192).

```sh
python3 -B /code/finetune/ocr_adapter/vision_ablation.py run \
  --lab /lab --input /input --out /out/run --adapter /adapter \
  --lock-sha256 "$LOCK" --branch "$BRANCH" --split "$SPLIT"
```

The original `adapter.merge` runs exactly once in every arm. Beforehand,
copy inactive BF16 matrices to CPU memory only, at most 202.5 MiB of
retained originals. Restore them byte for byte after merging. Check the
device, dimensions, distinct targets, model evaluation mode, attention
dropout and runtime. Record hashes of every targeted matrix before the
merge, at the joint state and after restoration. The caller must never
save derived weights. Terminate the process after inference.

Collect exactly `branch-summary.json`, `branch.json`, `batches.jsonl` and
`predictions.jsonl` under `results/branch36-BRANCH-SPLIT/`. The custom
summary name keeps these runs out of the ordinary stock and adapter
scorers. The adapter digest identifies the joint source in every arm.
The branch metadata and matrix records identify which updates remained
active. Compare all transferred hashes with the trusted source.

## Scoring and interpretation

```sh
python3 -B "$S" results --lock-sha256 "$LOCK" \
  --bn-small verified-small/train --bn-full verified-full/train \
  --bn verified-full/val --bps inputs/dev --print "$HOME/bangla-ocr-20261217/lines-dev" \
  --paper paper/dev > scores/branch36.json
python3 -B -m unittest discover -s "$REPO/finetune/ocr_adapter" -p 'test*vision_ablation*.py'
```

The [CPU scorer](score_vision_ablation.py) rechecks the named endpoints
and every applied matrix across all 20 runs. It verifies image order,
prompt sizes, generation, counts, warm-up, batches and timings. Compare
each fresh `none` and `full` prediction file against its historical digest.
A mismatch emits the run hashes, discrepancy flags and timing differences,
sets `eligible` false, withholds branch effects and exits unsuccessfully.
The old stock control used a different L40S for all splits except
`contrast`. The load interval includes matrix checking and restoration.
The benchmark interval excludes these checks. Treat timing differences
as descriptive.

Report all six [paired comparisons](DEFAULT35.md), including raw changes,
joint correctness, cap and blank errors, ordered decimal values and
grapheme edits. The primary binary outcomes require uncapped readings.
For each count report the signed interaction

```text
(full − text) − (visual − none)
```

This is the change in the effect of enabling the visual branch when the
text branch is already active. It also equals the change in the text
effect when the visual branch is active. Positive values mean more of
the named event, including more errors for error counts. Binary patterns
use the order `none, text, visual, full`, so `pattern_0001` counts events
seen only with both branches active. Keep faint, small, normal and blank
views separate and report success on all four within each matched group.
These development contrasts do not demonstrate transfer to new writers
or eligibility for deployment through Reader or Gateway.
