# Strength37 · paired10 handwriting adapter

## Development protocol · 17 December 2026

Freeze five coefficients before collecting any readings. Ask how much of
the full adapter's numeric improvement survives alongside stock handwriting
and printed readings. Use the published v1 parent and the final
`paired10-v1-full` adapter trained at `71cd1bb` on 15,492 examples.
Use all 1,316 previously examined development inputs at every coefficient.
No fitting, prompt selection, checkpoint search or reserved examples.
Report every point and every regression. This experiment cannot establish
generalization or select a release.

### Merge and controls

* Each invocation loads the verified BF16 parent into a fresh process.
  For integer `q` from 0 through 4, the coefficient is `q/4`. At q0 keep
  the parent untouched. At q4 call [the standard merge](adapter.py).
  At q1, q2 and q3 compute
  `BF16(FP32(W) + (q/2) * (up @ down))` once for each of 72 language
  attention projections. The original LoRA multiplier is two. Require
  FP32 factors and matrix products with TF32 matmul off. Round only the
  completed sum to BF16. Leave vision weights and all biases untouched.
* [strength.py](strength.py) pins both file hashes, the expected training
  device, the five manifests and the two shared scripts. Use the
  `781fadc` versions of `adapter.py` and `scripts/bench_ocr.py`.
  Keep the original training report and adapter read-only. Never export a
  merged checkpoint. Preserve the ordered projection digests before and
  after each merge in a separate `merge.json` that binds the three run files.
* Reproduce all ten archived prediction files from `verify08-v1-stock`
  and `paired10-v1-full` at q0 and q4. Hash the sorted default Python
  JSON encoding of the map from `qN-SPLIT` to prediction SHA-256, without
  a newline. The expected aggregate digest is
  `b523f8719fb349f1c09f9dff07d2e17f8dce9936b3ed9ed7f1edbe23c796a682`.
  Any mismatch invalidates the endpoint check. Compare identical starting
  projection hashes across all 25 runs, one distinct final hash per
  coefficient, and equality to the parent only at q0.

### Outcomes

Follow [default35](DEFAULT35.md) for normalization, caps, paired changes,
BPS sheet resampling and the 48 matched groups. Keep source denominators
separate. Count exact lines and blank abstentions only without a cap.
Retain every cap in error totals. Separate script-sensitive digit sequences
from ordered decimal values, including leading zeros. Track missing and
invented digits, empty positives, false reads, low overlap and caps.
Report ordinary grapheme edits even for capped text. The legacy counts
retain the original study definitions.

For each of the ten lower-to-higher pairs, report gains and losses on
the same rows. Also tabulate the five-bit success pattern in q0…q4 order
for each reference. Focus on how many **q4-only** digit successes on BPS
each intermediate retains and how many **q0-only** exact BN or printed
readings it keeps. Here “only” compares the two endpoints. Include
successes shared by both endpoints and by neither. Show blanks separately,
and all four field conditions both individually and jointly. These paired
counts describe tradeoffs without combining different tasks into a score.

| Development source | Inputs | Main comparisons |
| --- | ---: | --- |
| Verified BN handwriting | 499 | Grapheme errors, uncapped exact, shared wording and other wording |
| BPS composites | 401 | Exact text and digits, grapheme errors by sheet |
| Printed lines | 128 | Exact text, digit integrity, grapheme and word edits |
| Text-free paper | 96 | Correct abstention, alphanumeric or numeric false reads |
| Printed fields | 192 | Blank, normal, faint, small and all four jointly |

### Reproduction

Use the [isolated OCR lab procedure](../../docs/OCR-BENCH.md), one reserved
L40S matching the full training UUID hash, no network, `HF_HUB_OFFLINE=1`,
and read-only mounts. Keep the source tree layout. Use ordinary cache,
batch eight, seed 42, `OCR:`, greedy decoding and the 256-token limit.
Run each combination of `Q=0,1,2,3,4` and
`SPLIT=bn,bps,print,paper,contrast` with its pinned input directory.
The training directory contains the original `adapter.safetensors` and
`training.json`. Use fresh private destinations outside Git.

```sh
DIR="$REPO/finetune/ocr_adapter"
CUDA_VISIBLE_DEVICES='' python3 -B -m unittest discover -s "$DIR" -p test_strength.py
python3 -B "$DIR/strength.py" --lab "$LAB" --adapter "$TRAIN_DIR" \
  --input "$INPUT" --out "$NEW_RUN" --split "$SPLIT" --quarter "$Q"
```

Keep `summary.json`, `predictions.jsonl`, `batches.jsonl` and `merge.json`
together under `results/strength37-qN-SPLIT`. Compare file hashes with the
trusted host before scoring. Store the original report separately at
`results/paired10-v1-full-train.json`. Use the same workstation environment
as [the five-source verifier](STUDY.md).

```sh
python3 -B "$DIR/score_strength.py" results --verify-training
python3 -B "$DIR/score_strength.py" results --bn-small verified-small/train \
  --bn-full verified-full/train --bn verified-full/val --bps inputs/dev \
  --paper paper/dev --print "$PRINT_DEV" > scores/strength37.json
```

Keep raw predictions, rendered inputs, per-run digests and identities
private. Timings cover a single warm pass and exclude the merge.
Preserve the [offline and licensing restrictions](../../docs/MODEL-OPERATIONS.md).
No application, Gateway or Document Reader route changes.
