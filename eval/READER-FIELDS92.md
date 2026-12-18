# Do printed field reports preserve the model evidence?

The [receipt replay](../results/READER-RECEIPT-PAGES.md) found all
768 bands on 96 invented pages. The OCR and content checks passed
every page. Only 58 had every reading correct. Follow the same
evidence to Document Reader's extraction and issue lists. This
retrospective audit uses known, related data. It offers no new
accuracy estimate for unseen pages.

## Fixed inputs and boundaries

Rebuild the archived study 31 records against their original Reader
revision, checksums, orientation and crop versions. Use the frozen
432 distinct observations and calibrated scores, including all
repeated occurrences. Do not rerun or change a model. Verify the
calibration and observation receipts. Replay the 96 pages with
Reader `704f612` and Gateway `fd8ddc6abb` using pinned source files
outside either working tree. Use only Gateway's bare JSON parser
on the assembled local content. Never create chat wrappers, counters,
calls or usage. Keep the line transcript assembled by the harness,
local version and original scores distinguishable from native output.
This exercise cannot demonstrate a service response or a release.

Retain the original classification and page rejection rules. Count
all occurrences, including rejected crops, and discard partial pages.
Use upright grayscale copy pixels and placed lines in detection order.
Pass the same page to Reader's offline review with `check_amounts`
disabled and enabled. No required fields, length hints, expected
boxes, tables, role locations or answer text. Supply a single fixed
template with all four label spellings per role, as written in
[the original generator](receipt_pages_text.py). This gives the
extractor knowledge of the templates. Repetitions, distractors and
ambiguous dates are intentional.

| Role | Original claim | Reader kind |
| --- | --- | --- |
| receipt_number | নম্বর | id |
| grand_total | মোট | amount |
| issue_date | তারিখ | date |

## Measurements

Freeze both sets of extraction, comparison and issue records privately
before scoring. Compare their extraction fields, anchors, normalized
strings and digit checks exactly. Check each occurrence's indices,
text, script, copy box, calibrated word score and calibrated line score
against its placed source, including duplicates and non-observed values.
Map each word back to the original. Reproduce the original one-to-one
IoU assignment without using text for alignment. The acceptance floor
is 0.50. No copied confidence or inferred box may replace absent evidence.

Count all 288 field opportunities. Exactly 252 have a reference value
and 36 are absent. Score each field's raw string, value word positions
and role independently of normalized output. A complete observed field
requires the entire reference string, exact word sequence in the
assigned value span, and Reader status `observed`. Check the anchors
separately against the reference label span. For non-null values compare
the proposed normalization with the known generator interpretation.
Preserve ID zeroes. Remove only the source's currency decoration and
grouping from prices. Interpret year-last dates day first as generated,
while retaining Reader's ambiguity status. No normalized match earns
raw credit.

The primary diagnostic is **wrong observed fields with no linked issue**
in each condition. Count an observed value at an absent role, or a
wrong literal, value location or normalized value at a present role.
A linked issue is an inline extraction issue, an explicit field ID
or a page issue referring to at least one of that field's value words.
Report issues affecting only the anchors and unrelated page issues
separately. This is a local link test. It does not establish full
geometric warning coverage or whether the caller displayed an issue.
Count missing present values and false observations at absent roles
even when a warning exists. Report correct values held for review
or left unobserved, with no assumed human correction.

Report counts by role, label intervention, page and the 48 original
pairs. Distinguish complete pages with all expected claims observed
correctly and no false observation from pages meeting that condition
without any linked issue on their observed values. One failure on a
member fails the pair. Compare changes on the identical fields. Keep
the denominator fixed even for a refused page. No tuning, live
publication, threshold selection, real documents or new API calls.
