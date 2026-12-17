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
