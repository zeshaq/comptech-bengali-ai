# When to accept a Bengali reading result

**Proposed first pilot target.** A user can select a word on a printed
Bangla and English page, verify the original ink and see whether a
number needs review. The page travels through Document Reader and AI
Gateway with real usage records. This proposal is for agreement with
the owner and each caller *before* opening a release set. No thresholds
here grant access, select a model or change an application decision.

## Three decisions

| Decision | When to make it |
| --- | --- |
| Close an experiment | Every input is accounted for, controls and hashes check out, and an independent reviewer reproduces the results. Keep negative findings. |
| Carry a method forward | It improves the predeclared development measure against a matched baseline. Explain regressions and repeat on fresh sources. Keep the old method when an improvement hides risk elsewhere. |
| Recommend a limited printed pilot | One exact, approved package meets **all** the proposed quality, evidence and operational checks below on a sealed end-to-end run. Activation is a separate owner decision. |

## First product test

Use **at least 500 fresh printed pages** from unseen documents with
appropriate rights. Include pure Bangla, English and mixed text, both
digit scripts, identifiers with leading zeroes, two codes on the same
line, small numbers, repeat values, multiple layouts and input formats.
Include actual scans with agreed quality bands. Preserve natural
difficulty and specify each stratum's size before starting. Count a
source page once. Re-encodings and controlled orientation or brightness
variants are separate stress tests. Add blanks and unsupported layouts as
separate safety controls. No training, tuning, prompt selection or
threshold setting on these sources or their related templates.

Independently label text, original word polygons, line membership, order
and complete numeric fields. Resolve conflicting references before
sealing. Keep page IDs, labels and hashes private. Lock the model,
detector, preprocessing, prompts, decoder, review policy, scorer,
per-page budget and test roster before generating results.

| Proposed pass condition | Counting rule |
| --- | --- |
| **At least 99% of words correct and correctly located** | Match one to one in original coordinates, ignoring text during assignment. Propose polygon IoU ≥ 0.5, maximum cardinality then maximum total IoU with fixed ties. Count exact NFC text with correct script, case and punctuation. Divide by all reference words. Report extras and precision separately. |
| **At least 95% of complete pages correct** | At 500 pages require at least 475 exact. Every word and line must be present once, in order, correctly located and read, with no extra emission. A missed page, unsupported response, overflow, timeout or review counts as an incomplete page. |
| **Zero silent numeric errors** | Count each omitted, invented, split, merged, reassigned or misread number, including changed script, sign, decimal mark and leading zeroes. A failure is silent if the agreed caller-visible review or failure state does not cover the affected field or page before delivery. Any such event fails this test. |
| **Verifiable original evidence on every delivered result** | Require valid ordered line and word geometry, model scores, correct source and crop versions, and caller-bound Gateway usage. Disallow fabricated positions, copied confidence and silently substituted suggestions. |

A withheld or review-only field receives no automatic accuracy credit.
Charge failed pages all of their reference words. Count unmarked
missing numbers against numeric safety even when the model returns
nothing at that position. Keep raw and reviewed readings separate.
Report absolute counts, referral workload, extra readings and errors
by language, layout, source and format. Use document-level resampling
for uncertainty. A zero observed count cannot establish zero future
risk. A failed test closes that release attempt. If its errors inform a
fix, use a fresh blind release set for the next decision.

## Operation and ownership

* **Bengali AI** verifies the approved weights, processor, template,
  image, code, revisions and file hashes, and the exact serving identity.
  [Model operations](MODEL-OPERATIONS.md) describes eligibility.
* **Document Reader** checks the reading copy, strict response, real
  positions, versions and original coordinate mapping. Each caller owns
  its downstream decisions. Keep suggestions separate from original ink.
* **AI Gateway** must demonstrate native model discovery, usage,
  independent identity limits and revocation, cancellation, durable
  receipts, isolation, and a tested rollback target. No hosted or direct
  fallback on the Reader path. A standalone comparison on invented text
  conveys no deployment eligibility.
* Measure failure rate, median and p95 page latency, correctly read pages
  per hour, peak memory and headroom under the agreed concurrency.
  Count failed calls and retries. Check the caller's actual limits
  before any pilot. Performance budgets and tolerable review volume
  still need agreement. A speedup needs a repeatable baseline and an
  output parity check.

The [offline scoring guide](PILOT-SCORING.md) specifies the two
input ledgers and the tested counting rules. The software tests do not
fulfill any part of the release sample.

## Where the evidence stands

The [ordinary-spacing trial](../results/PRINT-SPACING59-RESULTS.md)
reached 236,984 of 258,048 correct placements (91.84%) and 4,047 of
12,288 complete page readings (32.93%). Those repeated readings use
known bands from 256 invented sources. They cannot substitute for the
fresh end-to-end test. On a [separate spacing panel](../results/SPACING78.md)
the primary change reached 92.32% and 36.36% respectively. Requiring
[twelve high-scoring readings to agree](../results/REVIEW81.md)
still left 53 unflagged numeric errors and only 449 of 4,096 pages
automatically correct. Neither method passes the research safeguards.
An [independent position detector](../results/SUPPORT91.md) also
failed the word and page safeguards at the same review budget as
its OCR-only control. Six high-scoring lines still had numeric errors.
On a fresh synthetic panel, [joint boundary scoring](../results/PARTITION89.md)
reached 92.59% correct placements and 37.36% complete page readings.
It merged five previously correct pairs of identifiers. A separate
[single-letter test](../results/LETTER100.md) found six code images
where all six OCR readers agreed with a wrong number at scores of
at least 0.99. Include alphanumeric controls and score each occurrence
against its intended field.
The two application identities have passed
[scripted checks](../results/READER-BODY-PROBE.md). No approved vision
package has yet passed the native evidence and usage requirements.

Handwriting, table structure and fact extraction have separate acceptance
decisions. For handwriting, compare against the frozen v1 control on new
writers and complete pages, including missing lines, conjuncts and
numeric errors. For tables require correct anchors, spans and empty
cells within the call budget. For extraction require the correct
source role, with abstention for absence or conflicting evidence. Do
not infer readiness for any of these tasks from the printed-page target.
See the [roadmap](ROADMAP.md) for the parallel studies.
