# Do greedy token scores flag OCR errors?

## Development protocol · 17 December 2026

Compare `base`, `v1`, `paired10-v1-full` and `fields11-v1-full` separately
on the [verified development inputs](OCR-VERIFIED-TRAINING.md) and
[matched fields](OCR-FIELD-CONTRAST.md). Keep the same image order, model
revision, adapter, `OCR:` prompt, BF16, ordinary cache, greedy decoding,
batch eight, seed 42 and 256-token cap. Each observed run needs its own
uninstrumented reference. Reject the pair if verification fails, including
any difference in raw or trimmed answers, token counts or truncation.
Keep raw predictions and scores private.

| Input | Text-bearing images | Blanks | Normalize both strings with |
| --- | ---: | ---: | --- |
| `print` | 128 | 0 | [gcer.norm](../eval/gcer.py) |
| `bn` | 499 | 0 | [hw_score.hn](../eval/hw_score.py) |
| `bps` | 401 | 0 | `hw_score.hn` |
| `contrast` | 144 | 48 | `gcer.norm` |

The [paired runner](../eval/token_runs.py) at `11babf5` verifies the frozen
development inputs. The [diagnostic](../eval/token_diagnostic.py)
also regenerates the anonymous contrast
images locally with [field_contrast.build](../eval/field_contrast.py),
checks the ordered manifest hash and joins every record before scoring.
Use the same Python 3.12, Pillow 10.2.0, RAQM and pinned Noto font as
the original render. Run each pair from the repository root.

```sh
python3 -B eval/token_runs.py "$TAG" "$KIND" "$DATA" "$ORIGINAL" "$OBSERVED"
```

The arguments select one of the four models and one input in the table,
followed by the original input directory and the two completed runs.
The runner calls `metrics(rows, kind)` only after the parity check.

## Line correctness and selective risk

* The target is one for an **uncapped exact** normalized reading and zero
  otherwise. An empty reading fails on text. On a blank, only an uncapped
  empty reading succeeds. Count empty and EOS-only answers separately.
  A stop token at step 256 completes the line. A missing stop token at
  step 256 counts as an error even if the strings match.
* Take the arithmetic mean and minimum of the conditional probabilities
  of the generated tokens through the first end-of-sequence token (EOS)
  inclusive. Exclude padding and prompts. Keep all 256 scores on a cap.
  Average these two statistics across lines with equal line weights.
  For each statistic report AUROC with higher scores favoring exactness.
  Give equal scores half credit, without rounding. Return `null` when
  either class is missing or a rate has a zero denominator.
* Retain a line when its minimum probability is at least **0.50, 0.90
  or 0.99**. Apply each cutoff alone, including empty and capped answers.
  Coverage is the retained fraction. Risk is the fraction wrong among
  retained lines. Report counts retained, wrong, wrong with text, empty,
  capped and affected by digit errors. Keep blanks separate throughout.
* On references with decimal digits, compare the ordered digits after
  dropping all other characters. Count a script-only change if the symbols
  differ but the per-digit decimal values agree. A missing leading zero
  or complete omission changes the values. Count invented digits on
  digit-free references separately. These checks ignore separators.
* Split each population by generated length, including EOS when present,
  into 1, 2–16, 17–64 and 65–256 tokens. Longer responses have more
  chances for a low minimum. Length also varies with model errors.

## Blank detection

Use the probability of EOS at step one, even when another token wins.
The source blank is class one. Report AUROC, mean squared probability
error (Brier score), and true and false positives and negatives at
**EOS probability ≥ 0.50**. A greedy EOS can win below that cutoff.
On sets containing only text, the Brier score is the mean squared EOS
probability and AUROC is undefined.

For contrast, compare all 48 blanks to all 144 text images, then to each
48-image condition separately. The same blanks recur in each comparison.
Report normal, faint and small readings separately, including fields read
exactly alongside a correct blank and losses to error or omission among
normal exact readings. Count groups with all four answers correct. Repeated
backgrounds, values and writer folders limit generalization.

These fixed diagnostics measure association on reused development sets.
Do not tune thresholds or infer calibrated accuracy, word locations,
Reader confidence or readiness to serve. Exercise the scorer offline with
`python3 -B -m unittest discover -s eval -p test_token_diagnostic.py`.
