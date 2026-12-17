# Bengali AI roadmap

**First product goal** is a verifiable reading of a printed Bangla and
English page in Document Reader. A user should be able to select a word,
see the source ink and distinguish the original text from a suggested
correction. Preserve Bengali and ASCII digits, leading zeroes, punctuation
and reading order. Flag a doubtful or incomplete reading for review.

This is a proposed sequence for 17 December 2026. Existing models and
application routes stay unchanged. The handwriting, language and GPU
experiments can run in parallel with work on printed reading.

## What we can demonstrate today

| Area | Measured result | What still goes wrong |
| --- | --- | --- |
| [Printed lines](../results/OCR-GPU-TRIALS.md) | The printed base read 245 of 256 rendered lines exactly at 44.64 lines/s on one L40S at batch 16. | All 11 errors involved mixed scripts. Nine changed the digit sequence even after script conversion. |
| [Handwriting](../results/OCR-VERIFIED-TRAINING.md) | On 499 prepared development lines, v1 improved from 488 to 447 grapheme edits after rehearsal. | One writer folder explains 39 of 41 fewer edits. On [111 real pages](../results/BONGABDO-PAGES.md), the best earlier combination still had 32.48% grapheme error. |
| [Short fields](../results/OCR-FIELD-CONTRAST.md) | Adding printed fields to full v1 training turned eight of 13 omissions into exact answers. | Five small readings were wrong. Three more blank inputs produced text. |
| [Tables](../results/OCR-SMALL-GRID.md) | A conservative offline detector raised matched lines from 43 to 173 of 241 on synthetic tables. | Eight tilted or surrounded tables remained unresolved. More crops mean more model calls. |
| [Bangla language model](../results/GEMMA-GPU-20261217.md) | Google Gemma and Comptech Gemma returned all fields exactly on 46 and 44 of 48 invented receipts. | Both could copy a real date into the wrong field. Preferred Bangladeshi wording does not establish factual accuracy. |
| [Reader and Gateway](../results/READER-BODY-PROBE.md) | Both caller identities passed the signed local exercise with scripted answers. | No approved private vision release. Neither OCR model supplies the required scored word positions. |

The tests use different inputs and units. A cropped-line result cannot
predict a whole-page result. A correct page transcript can hide merged
cells. The [scorecard and protocols](../results/README.md) retain both.

## Milestones and decisions

### 1. Trust the measurements · active

* **Bengali AI** maintains the [source inventory](HANDWRITING-DATA.md),
  split and parent histories, file hashes, image checks and scoring rules.
  Separate training, development and independent evaluation by source
  page and writer wherever possible. Measure wording overlap separately.
* Keep Reader fixtures, [new numeral forms](../results/BANGLALEKHA-TRANSFER.md)
  and [unused handwriting pages](../results/BN-UNUSED-PAGES.md) out of
  training, prompt choice and model selection. Use existing
  [private line fixtures](../results/HISTORICAL-LINES.md) only on the
  workstation. Report conflicting labels both included and excluded.
* Every comparison should account for all inputs, blanks, failures and
  caps. Reproduce reported aggregates from the frozen runs independently.

### 2. Read a printed page with evidence · first integration target

* **Reader** prepares the reading copy, maps coordinates to the original
  and checks the returned regions. **Bengali AI** evaluates the submitted
  model on line crops and whole pages. Measure Bangla grapheme errors,
  English word errors, mixed-script exactness, missed regions, reading
  order, word containment and changed numeric values separately.
* For the line operation, demonstrate exactly one line, real positioned
  words and scores, the requested crop version and measured token usage
  in strict JSON. Test blanks, omissions, repeats and wrong versions.
  [Plain text and line polygons](../results/OCR-SPOTTING.md) remain
  useful benchmarks. Never infer missing word positions or invent scores.
* Start with printed pages. Reader's next coverage includes photos, TIFF
  and PDF, mixed scripts and mapped boxes after rotation. Keep actual
  model results separate from scripted integration checks.

### 3. Qualify one private route · waiting for a candidate

* **Owner and Bengali AI** select an exact eligible vision release and
  lock. The current Gateway policy requires approved Apache 2.0 or MIT
  weights. Both OCR checkpoints and their derivatives remain offline.
  The staged Gemma packages have separate release issues. The verified
  Qwen text control has no approval for vision use or transfer.
* **Gateway and Reader** can exercise signed calls, per-page budgets,
  cancellations, receipts and independent revocation with synthetic data.
  **Bengali AI and Gateway** then check the real model-list, chat and
  usage response fields, offline processor and template, image digest,
  serving identity and evidence contract against the reviewed package.
* Only after approval, reserve one idle GPU by UUID and test invented
  pages through **Document Reader → AI Gateway → private model**.
  Compare quality, memory, timeouts and both identities. Demonstrate
  rollback and release the device. Production data, grants and routing
  need a separate decision. See [model operations](MODEL-OPERATIONS.md).

### 4. Improve handwriting and table extraction · parallel research

* Compare frozen controls, text adapters and adaptation of the final
  four vision blocks. Check difficult handwriting, conjuncts, faint
  fields, numeric strings, invented text on blanks and losses on print.
  Measure gains by writer and document, then on complete pages including
  detection failures. Keep the original models as rollback controls.
* Test whether handwritten numeral examples improve the same short
  fields at equal training cost. Check digit value and script independently.
  [Token probabilities](../results/OCR-TOKEN-DIAGNOSTIC.md) may help
  identify risky readings. Measure wrong answers at each coverage level
  before proposing any review rule.
* Verify cell ownership, spans, repeated values and empty cells. Measure
  added calls per page. Give Reader reproducible geometry findings for
  tilted grids and surrounding text before proposing any service change.

### 5. Extract facts and improve Bangladeshi Bangla · parallel research

* Score the original OCR reading, any suggested correction and the
  extracted value separately. Require a unique source span and the
  correct field meaning. Missing values should stay absent. Include
  distractor dates, names, prices, ambiguous labels and noisy text.
* Report schema failures and false fills alongside exact documents.
  Compare with deterministic extraction and account for review volume.
  Evaluate Bangladeshi phrasing separately with blind language review.
  Keep original text accessible whenever suggesting a correction.

## Engineering target across all milestones

Track time per page, throughput, median and p95 latency, peak allocated
and reserved GPU memory, headroom, failures and concurrent load. Compare
cost per correctly read page at matched quality. Count every request,
retry and referral. Test accelerated inference against the ordinary
cache and training against the serial reference. Document output
differences even when aggregate error is unchanged. See the
[GPU trials](../results/OCR-GPU-TRIALS.md), [handwriting batches](../results/BN-GPU-SCHEDULING.md)
and [training checks](../results/OCR-INPUT-PREFETCH.md).

**Next decision for the owner** is which eligible vision package, if
any, to authorize for offline evaluation. Production error tolerances,
review capacity and page budgets are still open. Research continues
independently. No production service level, rollout date or model
approval is implied by these benchmarks.

## Coordination references

This plan follows Document Reader's `docs/roadmap.md` at `16af5ef`
and AI Gateway's `docs/comptech/plan-document-reader.md` at
`554a7ce6ce`. Those repositories own the application and transport
contracts. This repository owns the model comparisons and release evidence.
