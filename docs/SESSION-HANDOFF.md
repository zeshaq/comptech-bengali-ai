# Bengali AI project handoff

## Resume here · 26 December 2026

The [seven-action issue batch](../results/LAB-BATCH-1226.md) completed.
See [dispatch and rollback](ISSUE-BATCH.md) and the
[archived error breakdown](../results/ERROR-01.md). The next decision
is clearance of physical scan pairs. The BPS development manifests
passed preflight. No training or live inference was started.

[Quality 02](../results/QUALITY-02.md) found that the fitted reliability
ranges made substitution impossible. No route changed. The development
split is not fresh evidence. Keep the 39 held-out books sealed.

The [virtual scanner](OFFLINE-JOBS.md#virtual-scanner) produced a
repeatable synthetic pair. Physical calibration awaits approved paired
sources. The [local worker view](OFFLINE-JOBS.md#local-worker-dashboard)
refreshes the approved nine-slot plan. No new work is admitted by it.

[Codex diagnostics](CODEX-HOOKS.md) separate codex and codex2 usage. Scheduled
workers record local invocation counters. Check native hook trust in
both CLIs in each clone before relying on model-request or shell counts.

Read through the first checkpoint heading for current work. See
[worker usage](OFFLINE-JOBS.md#routine-worker-usage) for compact task
inputs, advisory targets and private receipt generation. Routine workers
use Sol at low effort. Check the actual run banner for drift.

The [DATA-01 receipt](DOCUMENT-FACTORY.md#data-01-receipt--26-december-2026)
reconciles all ten collections and five PDF groups. The [DATA-02 Gazette audit](DOCUMENT-FACTORY.md#data-02-private-gazette-audit)
found raw Bengali characters on six of 386 inspected pages. All four
sampled openings mismatched the rendered ink. No training references
were verified. Resolve eligibility and overlap for the remaining sources
before further inspection. Keep the 39 test
books closed. The initial run counted metadata without a reserved PDF
hash list. Future runs require an explicit reservation decision.

OPS-01 added [versioned receipts and guarded pre-launch recovery](OFFLINE-JOBS.md).
Tests used synthetic jobs only. The [AI Lab plan](AI-LAB.md) covers
dashboard and worker sizing. The frozen reader remains `syllable-27`.

[DATA-03](DOCUMENT-FACTORY.md#data-03-financial-annotation-audit)
found 44 review candidates and 290 quarantined records. No financial
labels were approved. Leave real overlays pending sample approval.
[OPS-03](OFFLINE-JOBS.md#ops-03-reservation-drills) exercised a bounded
queue and all-or-nothing resource claims with synthetic slots. The live
launcher still requires one explicit reservation.

LAB-01 (#34) generates a static read-only inventory from synthetic
DATA-01 aggregates. Run `python3 -B scripts/lab_dashboard.py --demo /tmp/lab.html`
and open the file locally. Freshness is fixed at generation. Failed imports
report on stderr and preserve the last page. Review the aggregate contract
before considering real receipts. Keep individual records out.

LAB-02 (#35) adds `scripts.lab_comparison.compare` for synthetic aggregate
receipts. It rejects mismatched panels, splits, revisions, denominators
and mixed measured/simulated runs. Missing metrics stay null. Qualification
comes from registry metadata. Review the schema before dashboard integration.
Run `python3 -B -m unittest scripts.test_lab_comparison`.

[Selector 01](../results/SELECTOR-01.md) failed the development gate.
It added 75 extra words and gained no exact words. Keep the current
reader unchanged. The archived books cannot provide a fresh-source
evaluation. Confirm suitable cleared sources before any further study.

The [results dashboard](OFFLINE-JOBS.md#selector-01-reproduction) reports
the replay alongside the real scan preparation benchmark. At 32 CPU
workers all 2,459 line outputs matched serial with estimated throughput
of 2,543 crops/s. This excludes model time. The [synthetic sweep](../results/POOL-CPU.md)
is a separate control. No live concurrency change was made.

[Retry admission](OFFLINE-JOBS.md#recovery-and-retry-limits) blocks
unknown prior usage, exhausted targets and third attempts. The
[review queue](OFFLINE-JOBS.md#back-to-back-review-queue) completed
all approved slots and stopped. The original cutoff remains in force.

LAB-03 (#36) adds `scripts.workflow_validation.validate_workflow` for
version 1 offline replay plans. Ready stages sort by ID. The caller supplies
available artifacts and permitted model names. Eight synthetic tests passed
with `python3 -B -m unittest scripts.test_workflow_validation`, including a
self-dependency and an output that shadows an external artifact. Validation
covers declared budgets and model calls. Budget units and runtime enforcement
remain integration decisions.

## Research checkpoint · 20 December 2026

The silent-numeric line is closed. The [silent-numeric
diagnostic](../results/SILENTNUM.md) re-analysed the locked Pages 106 panel with no new read: no
caller-knowable field format is a practical catch for the silent numeric errors. The two formats
Pages 106 named referred none of the 18 silent errors in the original arm, and the only rule that
caught all of them referred 235 of 360 correct numbers. Harness, tests and report are on `main`
(PR #22).

The [self-rendering probe](../results/SELFRENDER.md) is done and negative under its fixed lines.
With the page's exact font it caught every silent error at no cost. With that font withheld it
caught 12 of 18 and 13 of 19 against the 14 and 15 needed, so no full study follows.

[Real 118](../results/REAL118.md) is done. On 91 development pages of real books the printed
PaddleOCR base read 93.53% of words against 77.23% for `syllable-27`, and 253 of 298 numbers against
214. Unfamiliar type was the main cause seen in 60 inspected
words, and joined columns account for most of the lost lines. The base stays lab
only because of its licence. The 39 test books stay closed.

[Real 119](../results/REAL119.md) is done. Muse Glimmer 1.5, Apache 2.0, read 92.15% of words and 228
of 298 numbers on the same crops in its 4-bit release. It is promising, but missed the number line.

**The next step needs the owner.** The options are a full-precision or FP8 run once an engine supports
version 1.5, a fine-tune on licensed scans, or a test on printed pages that have never been online.

**Start a new session from the [work plan](WORK-PLAN.md).** It lists the phases and the next work
packages, each with its inputs, exact behaviour and a pass or fail check, and says which a small
local model may do alone.

## Previous checkpoint · 19 December 2026

Seven printed page studies, three training studies, one lab-only model
comparison and the three real-scan studies are complete, reviewed and
on `main` (Pages 104 to 110, Blur 111, V1 Lines 112, Sharp 113,
Real 114, Prep 115, C116, W117). Eighteen fits of the printed recipe, nine
of them on blurred lines, are kept in the private lab folder and none
is released. Each panel has been read once by each model named in its
protocol. Any further read needs a new protocol. Phase 4 is decided: the
owner keeps the frozen `syllable-27` as the printed reader
([decision log](DECISIONS.md)).

**Start a new session from the [work plan](WORK-PLAN.md).** It lists
the phases and the next work packages, each with its inputs, exact
behaviour and a pass or fail check, and says which a small local
model may do alone.

### Done · Real 114, the first test on real scans

The [protocol](../results/REAL114-PROTOCOL.md), the harness
(`eval/real114.py`) and the [report](../results/REAL114.md) are on
`main` with this checkpoint. The protocol fixed the question, the
book split, the pinned segmenter, the set-aside rule, the scorer and
the lines before any test page was segmented; an independent review
checked the harness before the lock, and a second review checked the
report after scoring.

On 693 scored pages of the 39 test books — 329 of 1,022 set aside by
the fixed rule (286 by line count, 40 by width, 3 by both) — the six
blur fits read 30,918 fewer words, 819 fewer numbers and 127,102
fewer matched characters than their controls over six seeds. The
line was not met; the frozen `syllable-27` stays the printed reader.
The frozen reader read 60.65% of word tokens; books ranged from
25.73% to 96.47% and numbers failed independently of words. The
development hint held at five times the pages with a reviewed
scorer.

* **The test books have been read once,** by each of the thirteen
  models named in the protocol, on 19 December 2026. The 20,235
  blind crops, the ledger, the lock, the thirteen runs and the score
  are in the private lab folder. Any further read needs a new
  protocol.
* **The Reader's line finder still fails on these scans.** On 24
  development pages the pinned Reader prepared 12 without error;
  this study used the scan-service segmenter instead. The finding is
  its own short study (Prep 115 in the work plan), not part of Real
  114.
* **The owner's captures remain lab-only.** The growing collection of
  real captures with no transcripts, 73 of them printed documents,
  carries personal details and was not used.

### Done · Prep 115, the Reader's page preparation on real scans

The [protocol](../results/PREP115-PROTOCOL.md), the harness
(`eval/prep115.py`) and the [report](../results/PREP115.md) are on
`main` with this checkpoint. On all 1,159 pages of both splits, read
once each on 19 December 2026, the pinned Reader prepared 56.2%
without error; only 13.9% have bands usable under the definition the
protocol fixed; 410 pages collapsed a band over 256 pixels (the
tallest 1,787) and 98 produced no bands. The scan-service segmenter
matches the transcript within 1 line on 50.3% of pages, against the
Reader's 16.6%. Real 114's fallback to the segmenter is confirmed
necessary on 43.8% of pages. The finding goes to the Reader project
as a question, not a change — the three questions are in the report.

* **The run reads no text and no model output** — the page image
  only. No new text read of any test page happened.
* **Phase 3 is complete.** Real 114 and Prep 115 are both reported;
  phase 4, choosing the printed reader, is now closed too — C116, W117
  and D-01 are all done, and the owner decided on 20 December to keep
  the frozen reader ([DECISIONS.md](DECISIONS.md)).

### Done · C116, same-shape capitals in training

The [protocol](../results/C116-PROTOCOL.md), the harness
(`eval/c116.py`) and the [report](../results/C116.md) are on `main`
with this checkpoint. The augmentation did **not** remove the blur
fits' case errors. The training stages were rebuilt with more
same-shape capitals and small letters (case mix (4,3,3) instead of
(7,2,1), plus 2× oversampling of same-shape English words), and six
new fits were tested on a new 96-page panel carrying those letters,
locked before the first fit and read once by the frozen reader and
the six fits.

The three augmented blur fits made 135 case-only errors on the
same-shape letters against their controls' 13, and lost 170 of 27,477
sharp ordinary words (0.62%, against the 0.25% limit) and 11 sharp
numbers. The blur gain held — pages with a numeric error under blur
fell from 65 to 6, halved in every seed. Two of the three lines fixed
in advance were not met, so the augmentation is not kept and the
frozen `syllable-27` stays. This is evidence for D-01, not the
decision. The augmented controls read the panel's case almost
perfectly (0, 0 and 13 errors): the case mix is learnable without
blur, and blur is what breaks it.

* **The panel was staged, verified byte-for-byte and locked before the
  first fit,** and all six fits were listed in a model lock — with the
  four rebuilt stage digests — before any page was read. Each of the
  seven models read the same 4,320 blind crops once on 19 December
  2026. The crops, ledger, locks, runs and score are in the private
  lab folder; any further read needs a new protocol.
* **One fix was needed mid-flight.** The first fit crashed on the
  frozen word-exclusion pin; the wrapper was corrected to repoint that
  pin at the augmented word list, an independent reviewer recomputed
  the corrected hash and found the fix sound and fail-closed, and all
  six fits were re-run on one bundle. This and the other interpretation
  notes are disclosed in the report.

### Done · W117, the wide blur rule on real scans

The [protocol](../results/W117-PROTOCOL.md), the harness
(`eval/w117.py`) and the [report](../results/W117.md) are on `main`
with this checkpoint. The `wide` blur referral rule of [Pages
110](../results/PAGES110.md) — refer a page when its steepness is
below 565 — did **not transfer** to real scans. Reusing Real 114's
locked test stage (693 scored real-scan book pages) and its stored
frozen `syllable-27` reading, the unchanged rule referred 42 of the
653 pages carrying a numeric error — 6.4%, against the nine in ten the
protocol fixed — and none of the 40 pages without one. The coverage
line was not met.

Real scans are sharp to the measure: median page steepness is 996 on
the error pages and 1000 on the clean ones, against the 565 threshold
Pages 110 calibrated on blurred generated pages. Most real-scan numeric
errors are therefore not blur damage — 611 error pages are sharp and
unreferred. The rule is precise, every page it referred carries an
error, concentrated in four soft books, but its recall is 6.4% and its
ranking signal is weak (0.640). The threshold does not transfer, no
referral rule is proposed from it, and the frozen `syllable-27` stays.
This is evidence for D-01, not the decision.

* **The measure was CPU-only** — Real 114's stored segmenter crops and
  frozen-reader reading, with no re-read, no re-segmentation and no
  model runs. Every page's steepness and referral were computed and
  locked (measure `ff8e6c5f…`) before the referral was compared
  against the numeric-error labels. The measure and the scorer are
  pinned by SHA-256 and the Real 114 stage lock was verified before
  use.
* **An independent reviewer checked the protocol and the harness
  before the measure ran,** recomputing the measure on sample crops and
  finding no gap; the measure and the score were each run once. The
  report discloses the interpretive ~34% false-referral bound, the
  segmenter-crop unit mismatch and the degenerate span≈0 bands.

**Two things only the owner can supply.** A scan or phone photograph
of printed copies of our own generated pages would give real optics
with exact known text in typefaces the reader knows, which separates
capture from typeface. Transcripts for a sample of the owner's own
printed captures would allow scoring on them.

| Study | Result |
| --- | --- |
| [Pages 104](../results/PAGES104.md) | On 48 invented pages in four new layouts the scratch reader placed and read 1,881 of 1,889 words from the original and 1,880 from a JPEG copy. All 408 numeric words were exact. Only 41 and 40 pages were complete. |
| [Pages 105](../results/PAGES105.md) | On the same pages with a script switch or letters inside numeric tokens, 355 and 358 of 408 numeric words were exact. 36 and 35 pages carried a silent numeric error. Controls and ordinary words were unchanged. Every switched-token error exchanged Bengali and ASCII zero, or ASCII 8 and Bengali ৪. |
| [Pages 106](../results/PAGES106.md) | On 48 new pages with the same tokens, a text-only rule referred 26 of 48 wrong numeric words and 21 correct ones. A broader rule referred 30 wrong, 205 correct and every page. 20 and 18 pages still carried a silent numeric error. 18 wrong readings look like an ordinary number and no text rule can see them. |
| [Pages 107](../results/PAGES107.md) | Six captures of the Pages 104 pages. JPEG at quality 48, weak contrast and noise cost at most three words and no number. A 1.2-pixel blur left 1,672 of 1,889 words, six complete pages and a silent numeric error on 35 of 48 pages. A combined scan arm kept 1,845 words and 405 of 408 numbers. |
| [Pages 108](../results/PAGES108.md) | Six blur strengths on the Pages 104 pages. Up to 0.8 pixel the reader kept 99.10% of words and 406 of 408 numbers. At 1.0 pixel 27 of 48 pages carried a silent numeric error, mostly a comma read as a full stop. At 1.6 pixels 47.17% of words were exact. Small and serif regular type failed first. |
| [Pages 109](../results/PAGES109.md) | A sharpness measure fixed from the earlier crops, on 48 new pages in nine captures. It referred every page at 1.1 and 1.3 pixels of blur and no sharp, noisy, compressed or scanned page. At 0.9 pixel it caught three of 15 pages with a numeric error. It scores bold type as less sharp than regular type, and regular type fails first. |
| [Pages 110](../results/PAGES110.md) | A second blur measure that ignores stroke weight, on 48 new pages in ten captures. Its wider threshold referred all 56 pages with a numeric error and no sharp page, and 146 of 424 pages without one. Its tighter threshold caught one of five error pages in the scan arm. Serif regular failed from 0.75 pixel and sans regular barely failed. |
| [V1 Lines 112](../results/V1LINES112.md) | PaddleOCR v1, lab only, on the Blur 111 crops, scored as text. 95.23% of sharp words and 82.52% of sharp numbers read, and 122 knee pages with a numeric error against the scratch reader's 52. It met neither line. Its text was steadier under blur than the scratch reader's. |
| [Sharp 113](../results/SHARP113.md) | 96 sharp pages with 1,174 word forms and a blurred copy, read by the frozen reader, the six Blur 111 fits and six new fits of the same two recipes. Over six seeds the blur fits lost 67 of 54,846 sharp ordinary words and no numbers, and cut blurred pages with a numeric error from 143 to 15. All three lines were met. Blur fits make more letter-case errors on `x`, `S` and `O`. |
| [Real 114](../results/REAL114.md) | On 693 scored pages of real scanned Bangla books the blur fits read 30,918 fewer words, 819 fewer numbers and 127,102 fewer matched characters than their controls over six seeds. The line was not met; the frozen reader stays. |
| [Prep 115](../results/PREP115.md) | On all 1,159 pages of both splits the pinned Reader prepared 56.2% without error; only 13.9% have bands usable under the fixed definition, 410 pages collapsed a band over 256 pixels and 98 produced none. The segmenter matches the transcript within 1 line on 50.3% of pages. |
| [C116](../results/C116.md) | The training stages were rebuilt with more same-shape capitals and small letters and six new fits tested on a new 96-page panel carrying those letters. The three augmented blur fits made 135 case-only errors on the same-shape letters against their controls' 13 and lost 170 of 27,477 sharp ordinary words; the blur gain held. Two of the three fixed lines were not met, so the augmentation is not kept and the frozen reader stays. |
| [W117](../results/W117.md) | On Real 114's 693 scored real-scan pages and the frozen reader's stored reading — CPU only, no model runs — the unchanged Pages 110 `wide` rule referred 42 of the 653 pages carrying a numeric error (6.4%, against the nine in ten fixed) and none of the 40 without one. Real scans are sharp to the measure (median steepness 996 against the 565 threshold), so most real-scan numeric errors are not blur damage. The rule is precise but its recall is 6.4%; the threshold does not transfer and the frozen reader stays. |
| [Blur 111](../results/BLUR111.md) | Six fits of the unchanged recipe, three on stages with half the training lines blurred, and one locked panel of 48 new pages in ten captures. Knee pages with a numeric error fell from 52, 22 and 52 to 9, 2 and 3 of 144. Two blur fits read 90 and 85 fewer sharp words and one lost 15 development words, so the recipe failed its lines. One word form swings from 4 to 105 of 105 between fits. Control seed 1217 reproduced the frozen weights. |

**Reviewed.** Independent reviews of both harnesses and both reports
found no wrong number. The Pages 105 harness review came after its
read because no reviewer was available before the lock. Real 114's
harness was reviewed before its lock with all checks `OK`; its
report review caught one wrong prose range, which was corrected.
Prep 115's report review found no wrong number, overclaim or leak;
all seven checks were `OK`, and three observations below the verdict
line were addressed before the commit. C116 and W117 were each
independently reviewed — C116's harness before its fits and its report
after, its three wording corrections applied before the merge; W117's
protocol and harness before its measure ran, and its report before
this merge.

**Owner decisions on 19 December.** Training runs of the printed
reader are approved, starting with mildly blurred lines. Any vision
package under Apache 2.0 or MIT may be used for offline evaluation.
See the [decision log](DECISIONS.md). A full retrain of the scratch
reader takes about six and a half minutes on the reserved L40S.

**No vision package is eligible yet.** The licence choice is settled,
but [model operations](MODEL-OPERATIONS.md#gateway-eligibility) lists
no snapshot that passes. Both PaddleOCR checkpoints are CC BY-SA. The
Comptech Gemma LICENSE file omits two words of the Apache text, and
its publisher must issue a corrected revision. The staged Google Gemma
snapshot has no separate LICENSE and no vision approval. All four
contain file names outside Gateway's allowlist, and none has shown
native word positions with scores. The shortest path is a corrected
Comptech Gemma revision, then the file and response checks. The owner
allowed lab-only testing without waiting for a licence. The first
such run dropped PaddleOCR v1 for printed pages. Gateway's checks were
left as they are.

**Suggested next tasks, one per request.** D-01 is closed — the owner
decided to keep the frozen `syllable-27` — so the phase 4 reader question is
settled. Send the Prep 115 finding to the Reader project as
the report's questions. Test whether a smaller share of blurred lines
keeps the gain with fewer case errors (C116 showed the case mix is
learnable without blur; blur is what breaks it). Find out why the
unchanged recipe reads one reph conjunct 17 times with one seed and
105 with another. Test the `wide` blur rule on other
typefaces, type sizes and scan recipes. Test whether the knee scales with type size.
For the numeric errors a text rule cannot see, test one other source
of evidence: a second look at the digit crop, or an expected format
where a caller knows the field. Find out why one clean identifier was
split on Pages 109. The owner has confirmed that script switches
inside one number occur and that both separators are in use. Keep the published
models unchanged. No training job or deployment needs to be resumed.

Stages are built and verified with the workstation's system Python
and Pillow 10.2.0. A different Pillow release renders different bytes
and the verify step rejects the stage.

The lab's first GPU host is reserved for this project. Local Qwen
sessions can do the reading, lookups, test drafts and reviews for a
study when their server is up. Write or closely review anything that
defines a measurement yourself.

## Previous checkpoint · 18 December 2026

Use `codex/session-practices` for this checkpoint. The research through
study 103 is already on `main` at `cff8c0a`. The branch adds the
standalone [job runner](OFFLINE-JOBS.md) at `30024d5` and the
[digit comparison](DECISIONS.md) at `d92d35c`. Keep the published
models unchanged. No training job or deployment needs to be resumed.

**Task suggested then, since completed as Pages 104.** Establish a fresh printed development baseline
on cleared, unfamiliar layouts. Freeze the source split and expected
word positions before inference. Compare the same originals and JPEG
copies. Count exact words in position, complete pages, silent numeric
errors and referrals separately. Include leading zeroes, both digit
scripts and adjacent codes. Stop after one paired report and independent
review. Keep the proposed 500-page release set sealed.

| What to carry forward | What the evidence means |
| --- | --- |
| [Printed receipts](../results/READER-RECEIPT-PAGES.md) | On 96 synthetic receipts the scratch reader placed and read 2,930 of 2,976 words correctly. Only 58 pages were exact. |
| [Handwriting](../results/BONG76.md) | On 111 Bongabdo scans the learned layout brought stock v1 to 20.67% grapheme error and our three-reader ensemble to 21.17%. No page was exact. Keep these pages for diagnosis only. |
| [GPU transfers](../results/RING87.md) | Four reusable slots reduced pinned host memory by 73.47% with matching outputs and 99.6% of paired throughput. GPU reservation stayed unchanged. |
| [Reader and Gateway](../results/READER-BUDGET103.md) | Eight crops fit an empty ten-call allowance on each page. None fit three calls. Usage and envelopes were simulated. |

For handwriting, prioritize recognition on unfamiliar writers. Below
10% grapheme error is a proposed research milestone. The longer-term
1% goal remains unproven. Report missing lines, conjuncts, digits and
word errors alongside the page score.

The published OCR checkpoints remain evaluation-only under the
[Gateway requirements](MODEL-OPERATIONS.md). The owner must approve
an eligible vision package before a supervised trial. Require native
word evidence, real usage and rollback. No hosted fallback is enabled.

## Verification

The [1,976-check inventory](../results/CHECKS103.md) covers the earlier
research revision. At closeout 44 focused checks passed on the current
code. Four launcher dry runs and three archived result checks used no
GPU. The new launcher still needs its first supervised GPU execution.
Check reservations again at that point. The private lab access note
stays on the workstation.

```bash
PYTHONPATH="$PWD/eval:$PWD/scripts:$PWD" python3 -B -m unittest \
  eval.test_handwriting_schedule scripts.test_lab_job \
  scripts.test_bench_ocr eval.test_ocr_lines eval.test_real114 \
  eval.test_prep115 eval.test_real118 eval.test_selfrender eval.test_vision_lines
```

## Starting a short session

Follow [AGENTS.md](../AGENTS.md). Routine work defaults to Sol at low
effort in this trusted project. Keep one question per experiment and use
the [offline job runner](OFFLINE-JOBS.md) for training and benchmarking.
For a status request, check the saved receipt first. Reuse a completed
run and ask for one independent review at a major decision.
Check the [decision log](DECISIONS.md) before reopening a settled question.

## Purpose

Bengali AI develops and evaluates Bangla and English OCR models for
Document Reader. Document Reader owns page preparation, source positions
and user review. AI Gateway owns model access, caller identity and usage.
The current work is offline research. No model is approved for production.

Read the [roadmap](ROADMAP.md), [model operations](MODEL-OPERATIONS.md),
[acceptance proposal](ACCEPTANCE.md) and [handwriting data guide](HANDWRITING-DATA.md)
before starting a new experiment.

## Milestones

1. Establish data provenance and independent reproduction for each study.
2. Improve printed reading, word positions and numeric accuracy on fresh,
   held-out examples across image formats.
3. Resolve model licensing and response-format requirements.
4. Qualify a candidate with native word evidence, actual usage and
   independent checks.
5. Exercise the approved model through Gateway on one supervised GPU.
6. Seek product and platform approval before any live integration.

Handwriting and extraction continue as parallel research. Their current
results do not qualify a printed vision model.

## Recent findings

- Matched synthetic print tests showed an increase in Reader requests for
  manual review after JPEG compression. The [Reader comparison](https://github.com/zeshaq/comptech-document-reader/blob/main/bench/amounts/captures.md)
  reports 85 versus 426 warnings on 576 correct amounts.
- The handwriting detector reduced grapheme error rates on one 111-page
  diagnostic, but no page was exact and line boundaries remain unverified.
- Amount text can be read correctly and still be assigned to the wrong
  role. The independent [role test](../results/READER-ROLE99.md) supports
  checking the expected row and source evidence.
- Model agreement and high confidence still leave unflagged numeric errors.
  Preserve the original text and use independent validation.

## Continue the work

Use this worktree and a feature branch based on the intended revision.
Inspect `git status -sb` and `git log -5 --oneline` first. Preserve the
clean original checkout. To undo a local milestone, review
its diff and use `git revert <commit>` on the feature branch.
Keep model weights, raw predictions, credentials and customer data out of Git.
Check GPU reservations before any run. Use new output paths and keep
development, validation and held-out evidence separate.

The local GPU access procedure is intentionally kept outside this repository.
Do not put private network addresses, SSH details, service tokens or host
configuration in project documentation.
