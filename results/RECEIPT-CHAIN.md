# Separating receipt reading from field extraction

## Prespecified scoring · 17 December 2026

Use the [frozen receipt pairs](RECEIPT-PAGES.md) to answer three questions.
Can an extractor recover the original values from clean text? After OCR,
how often are the original labels and values still readable at the correct
positions? When that evidence survives, how often does the extractor
use it? Keep the comparison independent of training, prompt selection and
release decisions.

The [CPU scorer](../eval/receipt_chain.py) accepts decoded records in
file order through `compare(refs, documents, observations, outputs)`.
The caller binds the 432 unique inputs, observations, references,
processor, model identities and 96 document keys to the reviewed runs.
Each model in `outputs` supplies two complete lists of decoded answers.

* `source` uses the exact document text.
* `ocr` uses the original word readings separated by a single space,
  with one newline between the eight ordered lines. Keep empty emissions
  and empty lines. Reuse the same reading for a shared crop. Do not
  normalize, substitute digit scripts, trim words or add missing values.

Present the same [EXTRACT prompt](../llm-eval/gemma/cases.py) followed by
the chosen text in both views. Keep the three original Bengali keys,
all punctuation and literal currency units. Feed only that view to the
[deterministic parser](../llm-eval/gemma/field_check.py). The extractor
and review checks never receive the answer key or reference word locations.

## OCR and surviving evidence

The `ocr.distinct` results use 1,670 reference words. The
`ocr.occurrences` results use 2,976, including repeated crops. Assign
words using the [frozen geometry matcher](../eval/printed_evidence.py).
Require intersection over union of at least 0.5 in original crop
coordinates. First maximize one-to-one matches, then total overlap,
then choose the earliest prediction and reference indices. Text and
confidence have no influence on the assignment.

* `localized_exact` requires an exact word at a matched position.
  `position_errors` counts all missed or wrongly read reference words.
  Report extra emissions separately. `word_edits` measures token sequence
  edits, including empty emissions. The ordered whole-line measure
  requires all matched words in order with no extra region.
* Compute digit edit distances inside each matched word. Add every
  digit in missed or extra words. `digit_edits` keeps scripts distinct.
  `digit_value_edits` compares each digit by value and preserves leading
  zeroes. Report wrong scripts on otherwise identical digit sequences
  and a lost first zero separately. Do not convert these measures into
  revised readings.
* `ocr.by_field` counts exact matched prefix words, located value
  words, exact positioned values and unique original substrings
  separately. For a role-specific quotation require the complete line
  matched in order, an exact role prefix and nonempty words at every
  value position. The full value must occur once in that view at the
  corresponding code point offsets. `surviving` additionally requires
  the original literal. A receipt survives when all its present fields
  survive. Missing fields remain in the receipt correctness test. Absence
  itself has no positive ink span.
* `ocr.edited_word` gives the paired location and reading of the edited
  word and exact control readings on that same line. This is distinct
  from a change in the downstream answer.

## Extractors and review

Apply the [strict JSON and schema parser](../llm-eval/gemma/score.py)
unchanged. A generation without a stop must use all 128 allowed tokens.
Count syntax errors, schema errors and missing stops separately. A valid
object that hits the cap without stopping earns no credit. A stop at
token 128 is valid. A deterministic referral or unusable model answer
makes all three fields unavailable. Neither receives credit for nulls.

Within `deterministic` and each entry in `models`, both views report
receipt totals, field totals, individual keys, paired outcomes and
review counts. Report all rows regardless of referral.

| Count | Criterion |
| --- | --- |
| `exact` | A returned answer equals the original literal or the required null. All three must agree for an exact receipt. |
| `unique_exact` | Each correct non-null literal occurs exactly once in the presented text, as in the frozen receipt score. |
| `evidence_exact` | Each correct non-null literal also has a complete quotation at its own role. Clean text uses the supplied reference positions. OCR uses matched word regions. |
| `surviving_exact` | Count exact answers on the surviving subset. Divide by `surviving` only when nonzero, alongside unconditional accuracy. |

A returned string is absent from the view (`unsupported`), repeated
(`ambiguous`) or unique. Unique strings separate into whole values
copied from the requested role (`role_copy`), values at another role
(`wrong_role`) and strings without such evidence (`unique_unverified`).
`corrupt_copy` counts literal copies of a wrong OCR value at the correct
role. `exact_without_quote` flags correct answers without a unique quote.
Neither is evidence of successful repair. Report omitted values, false
fills and correct nulls against the original presence labels. Field digit
comparisons use only non-null comparable values. Charge missing answers
separately in the field counts.

Count coverage and retained errors for the parser, the frozen
[role check](../llm-eval/gemma/role_review.py) and exact agreement with
the parser. Keep the first referral reason under each rule. Distinguish
retained literal correctness from retained evidence-backed correctness.
A rule that keeps no rows has undefined retained accuracy.

For each A/B intervention and distractor group, report both, one or
neither receipt exact, focus accuracy on both, missed or spurious changes
and changes to unrelated answers. Count observed changes only when both
answers were available. `transition` compares the same extractor on
clean text and OCR. Report losses, gains, both exact and neither exact
per field, receipt and complete pair. Separate losses with surviving
evidence. These paired counts describe the effect of changing the input.
They cannot establish why an individual model answered as it did.

Run the isolated tests with
`python3 -B -m unittest discover -s eval -p test_receipt_chain.py`.
The tests build separate synthetic pairs in memory and require no model
outputs, private files or device access.

## Matched results · 17 December 2026

**Absent fields were the largest source of incorrect receipts.** With
perfect source text, both checkpoints returned all 252 present fields
exactly. The Google model filled 15 of the 36 absent fields and Comptech
filled 19. Every false fill was a unique quotation from another role.
All 384 generated answers passed strict JSON and schema checks. None
reached the cap. These documents show why quoting a real span and
returning a valid object are insufficient tests of factual accuracy.

### Reading and evidence

This experiment uses the original line images. The [Reader page
replay](READER-RECEIPT-PAGES.md) is a separate preparation of the same
underlying receipts. All controls and observations here used the
[locked scratch recognizer](PRINTED-SCRATCH.md) at batch 32.

| Unit | Exact lines | Located / reference words | Located and correct | Extra words | Word sequence edits | Digit edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unique raster | 409 / 432 | 1,670 / 1,670 | 1,647 | 2 | 25 | 10 / 2,496 |
| All uses | 722 / 768 | 2,976 / 2,976 | 2,930 | 4 | 50 | 20 / 4,364 |

Of the 96 ordered receipts, 58 were exact throughout and 92 preserved
all present field evidence. Each field appeared 84 times. All 84 numbers,
84 dates and 80 totals survived at their original roles. The four
incorrect totals retained the digit sequence but failed literal equality.
Across the whole receipts, 668 of 672 matched digit-bearing words
preserved the exact digits. There were no script-only errors or lost
first zeros. Digit value edits equalled digit edits in both rows.
A digit that crosses a word boundary can count twice, once missing and
once extra. Each of the 48 edits was located, changed and read correctly
in both members. All 134 unchanged positions on their edited lines were
also correct in both members.

### Model answers

| Model and input | Exact receipts / 96 | Exact among surviving receipts | Exact fields / 288 | Present values correct / 252 | Correct nulls / 36 | False fills by number, total, date |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Google, source | 81 | 81 / 96 | 273 | 252 | 21 | 12, 0, 3 |
| Google, OCR | 77 | 77 / 92 | 268 | 248 | 20 | 12, 1, 3 |
| Comptech, source | 77 | 77 / 96 | 269 | 252 | 17 | 12, 4, 3 |
| Comptech, OCR | 74 | 74 / 92 | 265 | 248 | 17 | 12, 4, 3 |

In each view, literal, unique-exact and evidence-exact counts agreed for
both models. All present answers copied their role and retained their
digits, including the four corrupted totals copied from the OCR reading.
Every surviving present value was recovered. None of the 36 missing
fields provided positive evidence. Both models wrongly filled every
absent number in both views. No response was missing, ambiguous, invented
outside the input or an omitted present value.

| Transition from source to OCR | Correct in both | Lost | Gained | Wrong in both |
| --- | ---: | ---: | ---: | ---: |
| Google, fields | 268 | 5 | 0 | 15 |
| Google, receipts | 77 | 4 | 0 | 15 |
| Google, complete pairs | 36 | 2 | 0 | 10 |
| Comptech, fields | 265 | 4 | 0 | 19 |
| Comptech, receipts | 74 | 3 | 0 | 19 |
| Comptech, complete pairs | 34 | 1 | 0 | 13 |

One Google receipt and one complete pair lost exactness even though all
present field evidence survived. Google gained a false fill on one
absent total. Losses can overlap pre-existing errors, so four corrupted
fields need not cost four exact receipts. Neither model repaired a lost
literal. These are paired observations under a change of input, with
no causal assignment to particular surrounding words.

### Intervention checks

Each entry gives pairs with both, one and neither receipt correct,
followed by the count with both focal answers correct in parentheses.
Each intervention covers 12 pairs. The last two rows regroup the same
48 pairs by distractor repetition.

| Pair type | Google source | Google OCR | Comptech source | Comptech OCR |
| --- | --- | --- | --- | --- |
| Value | 12/0/0 (12) | 12/0/0 (12) | 12/0/0 (12) | 12/0/0 (12) |
| Role disappears | 7/5/0 (7) | 6/5/1 (6) | 5/7/0 (5) | 5/6/1 (5) |
| Absent | 7/0/5 (7) | 6/0/6 (7) | 6/0/6 (6) | 5/0/7 (6) |
| Distractor | 12/0/0 (12) | 12/0/0 (12) | 12/0/0 (12) | 12/0/0 (12) |
| Distinct | 19/2/3 (19) | 19/1/4 (19) | 18/3/3 (18) | 18/2/4 (18) |
| Repeated | 19/3/2 (19) | 17/4/3 (18) | 17/4/3 (17) | 16/4/4 (17) |

All missed changes occurred in the role intervention. Google missed
one on source and two on OCR. Comptech missed three on each. Both models
changed the answer spuriously in four absent pairs in each view. No
unrelated field changed within a pair. All four spurious changes involved
the number. Every receipt places the issue date earlier than the expiry
date and the total above the item price where both are present. These
templates cannot rule out shortcuts based on value or chronology.

### Review coverage

The deterministic parser returned **zero** of 96 in each view. It
referred 80 for unresolved roles and 16 for unsupported shapes. Agreement
with that parser consequently kept zero model answers. The separate
role check also kept zero, citing an unrecognized clause on all 96
receipts for each model and view. All correct and incorrect answers went
to review. Retained literal and evidence-backed accuracy are undefined.
The existing checks do not resolve the false fills on these shapes.

### Runtime and reproduction

The [launcher](../llm-eval/gemma/receipt_lab.sh),
[runner](../llm-eval/gemma/receipt_run.py) and
[binding and scoring code](../eval/receipt_experiment.py) were locked
at `c44e32a`. The two L40S devices were reserved together for one
offline process per model. Both used vLLM 0.35.0, Torch 2.14.0+cu132,
Transformers 5.25.1 and compressed-tensors 0.20.1. The launch requested
BF16 and tensor parallel degree two. Batches of four alternated which
view ran first while keeping pairs together. Prefix caching, thinking
and guided generation were off. Eager, greedy runs used seed 42 with
128 new tokens and a maximum length of 1,024. Each view had 24 batches.

| Model, view | Input / output tokens | Warm seconds | Requests/s | Batch p50 / p95 seconds |
| --- | ---: | ---: | ---: | ---: |
| Google, source | 22,812 / 4,298 | 61.09 | 1.57 | 2.55 / 2.71 |
| Google, OCR | 22,830 / 4,303 | 61.06 | 1.57 | 2.56 / 2.71 |
| Comptech, source | 22,812 / 4,325 | 57.81 | 1.66 | 2.40 / 2.54 |
| Comptech, OCR | 22,830 / 4,325 | 57.73 | 1.66 | 2.40 / 2.54 |

Google loaded in 55.42 seconds and Comptech in 53.42 seconds. Warmup
was 1.60 and 1.59 seconds respectively. Sampled GPU memory peaked at
40,343 and 40,327 MiB **per card**. Initially 45,458 of 46,068 MiB were
free on each card. Peak usage subtracted from that initial free value
leaves an estimated 5,115 and 5,131 MiB. The raw report subtracts usage
from total memory and so includes the 610 MiB platform reservation.
Free memory was not sampled throughout. These timings exclude transport,
OCR and Gateway and use the packages as staged. They do not isolate a
training or precision effect.

| Item | Revision or SHA-256 |
| --- | --- |
| `google/gemma-4-31B-it` | `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| `zeshaq/comptech-gemma-bangla` | `85e877da0194d48041fcdf91292fa55c21cb1b30` |
| Paired run lock | `c9ff60fdfe8ba9085104e10d6e850bdeba4b7baee1cdbd416b7a2ece2358b17b` |
| Blind prompt stream | `aff0baa7ca79199318f3ed7566e8606c42331419e25cc38bca3611cbc213eae4` |
| Identical input IDs across models | `0f437417c8ab060657a3a764097d7515b27d9d68aa92f864167863dfe7770198` |
| Aggregate report | `ff0685f2be1007ee48da7e2025a923e64878b5ee0dd957100708eb11d334c588` |

Recheck the frozen runs with the private receipts, original OCR run
and two text directories, keeping all raw files outside Git.

```sh
umask 077
PIN=c9ff60fdfe8ba9085104e10d6e850bdeba4b7baee1cdbd416b7a2ece2358b17b
python3 -B eval/receipt_experiment.py score "$RECEIPTS" "$OCR" "$TEXT" --lock-sha "$PIN"
```

An independent study check compared the complete ordered reading of
every original raster with its Reader-prepared counterpart. Text agreed
on all 432 distinct lines and all 96 documents. None of the 432 line
score pairs was numerically identical. Keep image, box, observation
and confidence records separate across these two preparations.
