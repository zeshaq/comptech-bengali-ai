# Bengali AI decisions

Record a date, decision, rationale, evidence, owner and what would
change the decision. Keep predictions and individual source details
in private storage.

## 26 December 2026 · keep training and physical calibration on hold

The [batch](../results/LAB-BATCH-1226.md) verified historical rehearsal
inputs but found no newly cleared training pages or authorized physical
pairs. The project owner can reopen the relevant study after clearance,
a locked evaluation plan and an explicit resource decision. The
[error analysis](../results/ERROR-01.md) does not justify a route change.

## 26 December 2026 · retain the original confidence signals

The lab declined to promote the [Quality 02](../results/QUALITY-02.md)
maps. Edge strength did not improve Brier against constant estimates.
Native recalibration improved over a constant and lost to the raw score.
The project owner can revisit routing with comparable reader evidence
on separately cleared sources. No threshold adjustment on these books.

## 26 December 2026 · keep the first selector offline

The lab rejected the [bounded fallback rule](../results/SELECTOR-01.md)
after it added 75 extra words with no gain in exact matches. The owner
can reconsider routing after a separately approved study with distinct
sources, numeric risk controls and a demonstrated net improvement.
The real-scan CPU measurements concern preprocessing alone. Keep live
worker counts unchanged pending a representative end-to-end trial.

## 26 December 2026 · propose an inference-time routing study

The lab will keep the current reader unchanged. [Hybrid 01](../results/HYBRID-01.md)
gained 237 development words only with the benefit of reference text.
The project owner must approve the next study on separate cleared sources.
Reconsider routing after a locked selector beats the primary control
within the agreed numeric risk, referrals and page cost limits.

## 20 December 2026 · Muse Glimmer 1.5 is a candidate worth developing

[Real 119](../results/REAL119.md) gave Meta's 4-bit Muse Glimmer 1.5 the Real
118 crops, with every line fixed before it read a real scan. It read 92.15% of
words against the PaddleOCR base's 93.53%, and 228 of 298 numbers against the
247 needed to be called competitive. It is clearly better than `syllable-27`
and its licence is Apache 2.0. The protocol's next step is to consider
fine-tuning on licensed scans. Any fine-tune, full-precision run or release
check needs its own request. Reopen if pages no model can have seen change
the order, or if the Gateway checks rule the package out.

## 20 December 2026 · A pretrained reader leads on real scans

[Real 118](../results/REAL118.md) gave the frozen `syllable-27`, PaddleOCR v1
and its printed base the same 2,459 line crops from the six development books.
The base read 93.53% of words against 77.23% and 253 of 298 numbers against
214, and met the line fixed in advance. v1 read more words but 51 fewer
numbers, and did not. Under the protocol, the small reader is no longer
extended for real scans and the search moves to a pretrained model with a
usable licence. The base stays lab only: it is CC BY-SA and returns no word
positions. `syllable-27` remains the printed reader until a replacement
qualifies. Reopen if pages the base cannot have seen reverse the order.

## 20 December 2026 · Redrawing numbers is not pursued as a check

The [self-rendering probe](../results/SELFRENDER.md) compared each emitted
number and its close alternatives with the stored pixels of the locked Pages
106 panel. With the page's exact font it caught all 18 silent errors and
referred no correct number. With the page's typeface family withheld it caught
12 of 18 in the original and 13 of 19 in the copy at a 5% cost, against the 14
and 15 fixed in advance. Real documents rarely come in a font we hold, so no
full study follows. The owner agreed to run the probe as a short check and then
move to real scans. Reopen for a caller whose documents use a known font that
we hold.

## 20 December 2026 · The frozen reader stays; no blur-trained reader replaces it

The owner decided the phase 4 question (D-01): `syllable-27` stays the
printed reader, and no blur-trained reader replaces it. The options were to
replace `syllable-27` with a blur-trained reader, keep it, or keep it and
carry C116/W117 first; the evidence points to keeping it.
[Real 114](../results/REAL114.md) showed the blur fits read real scanned books
worse than their controls over six seeds — 30,918 fewer words, 819 fewer
numbers and 127,102 fewer matched characters — so the line fixed before the
test was not met. [Prep 115](../results/PREP115.md) showed the pinned
Reader's page preparation fails on 43.8% of real scans, so the scan-service
segmenter stays. [Sharp 113](../results/SHARP113.md) showed the blur recipe
keeps its gain on generated pages but introduces letter-case errors on the
same-shape letters; [C116](../results/C116.md) showed that rebuilding the
training stages with more same-shape capitals does not remove them; and
[W117](../results/W117.md) showed the Pages 110 `wide` blur referral rule does
not transfer to real scans, referring 6.4% of the error pages. C116 and W117
have now been carried and both failed, so the owner keeps the frozen reader.
On letter case (O-04, whether case matters to Reader's callers): the decision
keeps the frozen reader, whose own case errors — 34 on the C116 panel — are
accepted as the status quo, and it does not turn on O-04, because the blur
recipe fails on real scans for reasons independent of case, so there is no
viable replacement for O-04 to favour. O-04 stays open for any future
reconsideration of a different reader. Reopen if a reader is produced that
reads real scans no worse than the frozen reader on the Real 114 line, or if
the Reader project answers Prep 115's page-preparation questions and the
owner's scan-and-photo package (O-01) opens a training path on these
unfamiliar typefaces.

## 20 December 2026 · The wide blur rule does not transfer to real scans

[W117](../results/W117.md) tested whether the `wide` blur referral rule of
[Pages 110](../results/PAGES110.md), unchanged — refer a page when its
steepness is below 565 — also refers the real-scan pages that carry a numeric
error. The protocol, the measure, the panel and the two lines were fixed
before the measure ran, on Real 114's 693 scored pages and its stored
frozen-reader reading, CPU only with no model runs. The rule referred 42 of
the 653 pages carrying a numeric error — 6.4%, against the nine in ten fixed
— and none of the 40 without one, so the coverage line was not met. Real
scans are sharp to the measure, median page steepness 996 against the 565
threshold Pages 110 calibrated on blurred generated pages, so most real-scan
numeric errors are not blur damage: 611 error pages are sharp and unreferred.
The rule is precise — every page it referred carries an error, in four soft
books — but its recall is 6.4% and its ranking signal is weak (0.640). The
threshold does not transfer, no referral rule is proposed from it, and the
frozen `syllable-27` stays. This is evidence for the phase 4 decision (D-01),
not the decision itself, and D-01 still needs the owner. Reopen only with a
threshold recalibrated on real scans or a different measure, if the weak
signal is ever worth chasing.

## 19 December 2026 · More same-shape capitals do not remove the blur fits' case errors

[C116](../results/C116.md) tested whether rebuilding the training stages
with more same-shape capitals and small letters — case mix (4,3,3) instead
of (7,2,1), plus 2× oversampling of same-shape English words — removes the
blur fits' case-only errors. The protocol, the panel, the six fits and the
three lines were fixed before any fit. On a new 96-page panel carrying the
same-shape letters, the three augmented blur fits made 135 case-only errors
on the same-shape letters against their controls' 13, and lost 170 of 27,477
sharp ordinary words (0.62%, against the 0.25% limit) and 11 sharp numbers.
The blur gain held — pages with a numeric error under blur fell from 65 to 6,
halved in every seed. Two of the three lines were not met, so the
augmentation is not kept and the frozen `syllable-27` stays the printed
reader. The augmented controls read the panel's case almost perfectly (0, 0
and 13 errors): the case mix is learnable without blur, and blur is what
breaks it. This is evidence for the phase 4 decision (D-01), not the
decision itself, and D-01 still needs the owner. Reopen with a different
blur share, a case-aware loss, or the owner's answer (O-04) on whether
letter case matters to Reader's callers.

## 19 December 2026 · The scan-service segmenter stays the project's line segmenter for real scans

[Prep 115](../results/PREP115.md) measured the pinned Reader's page
preparation on all 1,159 pages of both splits: 56.2% prepared without
error, 13.9% usable under the fixed definition, 410 pages with a
collapsed band over 256 pixels and 98 with no bands. The segmenter
Real 114 fell back to matches the transcript within 1 line on 50.3%
of pages, against the Reader's 16.6%. The fallback is confirmed
necessary on 43.8% of pages, so the segmenter stays the project's
line segmenter for real scans, and the finding goes to the Reader
project as a question, not a change. Reopen if the Reader project
answers the report's questions — a documented input-size
precondition, or a fix to the collapsed-band behaviour — or if the
owner's scan-and-photo package shows the failures are typeface-
rather than scan-driven.

## 19 December 2026 · The blur fits do not transfer to real scans

[Real 114](../results/REAL114.md) tested the blur recipe on real
scanned book pages, with the protocol, the split, the segmenter and
the lines fixed before any test page was segmented. Over six seeds
on 693 scored pages the blur fits read 30,918 fewer words, 819 fewer
numbers and 127,102 fewer matched characters than their controls, so
the line fixed in advance was not met. The protocol's own
consequence applies: the frozen `syllable-27` stays the printed
reader, and no fit is released. The recipe keeps its gain on
generated blurred pages ([Sharp 113](../results/SHARP113.md)); it
does not transfer to real scans, whose typefaces the fits did not
train on. This is evidence for the phase 4 decision, not the
decision itself. Reopen with the owner's scan-and-photo package,
which separates capture from typeface on known text, or with a
recipe trained on unfamiliar type.

## 19 December 2026 · Carry the wide blur rule to one further test

The [second blur measure](../results/PAGES110.md) met both lines fixed
before its read with either threshold. Only the wider one covered the
noisy, compressed scan arm, at the cost of referring 146 pages without
a numeric error. Carry `wide` to one further test on other typefaces,
type sizes and scan recipes. Do not propose it to Reader on this
evidence. Drop `tight` and the Pages 109 rule. Reopen `tight` only
with a measure of noise beside it.

## 19 December 2026 · Test the blur recipe on real scans next

[Sharp 113](../results/SHARP113.md) met all three lines fixed before
its fits: over six seeds the blur recipe lost 0.12% of sharp ordinary
words, lost no sharp number and at least halved blurred pages with a
numeric error in every seed. The sharp loss in
[Blur 111](../results/BLUR111.md) came from one word form on a narrow
panel. The blur recipe is now a candidate for a test on real scans. It
is not a replacement for `syllable-27`, which stays the printed reader.
Its rise in letter-case errors must be measured on that test. Reopen
if real scans do not show the gain.

## 19 December 2026 · Treat script switches and both separators as real

The owner confirmed two facts about real documents. A number can
switch digit script part way through. Both the comma and the full
stop are in use as separators. The [Pages 105](../results/PAGES105.md)
errors on switched numbers are therefore a real risk and not an
artefact of the test, and a comma read as a full stop changes a
value. Keep both in every numeric panel. Revisit if Reader's callers
report otherwise for a given document type.

## 19 December 2026 · Drop PaddleOCR v1 for printed pages

In [one lab-only read](../results/V1LINES112.md) PaddleOCR v1 met
neither line fixed in advance. It read 95.23% of words and 82.52% of
numeric words on sharp printed crops and had more pages with a numeric
error than the scratch reader under blur. Do not build word evidence
or a Gateway exception for it for printed pages. Its steadiness under
blur and its handwriting results are separate questions. Reopen for
print only with a prompt or adaptation shown to keep digit scripts.

## 19 December 2026 · Keep the frozen reader after the first blur fits

[Blur 111](../results/BLUR111.md) fitted the unchanged recipe on lines
of which half were blurred. All three seeds cut pages with a numeric
error under blur by more than half. Two seeds read about 90 fewer
sharp words than their controls and one lost 15 development words, so
the recipe failed two of the three lines fixed before training. Keep
`syllable-27` as the printed reader. Do not use any Blur 111 fit
outside the lab. Reopen with a sharp panel of several hundred word
forms and more seeds, which can tell a real sharp-page cost from one
unstable word form.

## 19 December 2026 · Lab-only testing does not wait for a licence

The owner allows lab testing of a vision package whose licence check
fails, because nothing leaves the lab. The exception covers offline
runs on the reserved lab GPUs only. It does not cover a release, a
live Gateway route, a caller-visible answer or sharing adapted
weights. The CC BY-SA terms of both PaddleOCR checkpoints still apply
if an adaptation is ever shared. Gateway's own licence and file checks
stay as they are until a direct lab run shows a package is worth a
supervised trial. The first such run is PaddleOCR v1 on pages the
scratch reader has already read.

## 19 December 2026 · Owner decisions on training and model licences

The owner approved the first training runs of the printed reader since
the current one was frozen, starting with mildly blurred lines. Each
run stays offline, starts from a written protocol and is judged on new
pages against the frozen reader. The owner also confirmed that any
vision package under Apache 2.0 or MIT may be used for offline
evaluation. A named package still needs its exact weights, licence
file and lock checked under the [Gateway requirements](MODEL-OPERATIONS.md)
before a supervised trial. Neither decision approves a release.

## 19 December 2026 · Keep both referral rules as measurements only

The [text rules](../results/PAGES106.md) left a silent numeric error on
about two pages in five. The [sharpness rule](../results/PAGES109.md)
caught three of 15 error pages at the blur knee. Neither is proposed to
Reader. Each was fixed on earlier readings and tested once on a new
panel. Reopen with a rule that sees more than the text, or a sharpness
measure that accounts for stroke weight, and a new panel.

## 19 December 2026 · Report withheld pages apart from referrals

An offline page study has no caller-visible notice. [Pages 104](../results/PAGES104.md)
therefore records every observed page as automatic and fixes referrals
at zero. Pages the Reader path cannot prepare or validate are counted
as withheld, with no credit and no coverage for their numbers. This
follows the [pilot scoring](PILOT-SCORING.md) rule against inferring a
notice from a missing result. Revisit when a native Reader response
with real notices can be scored.

## 18 December 2026 · Preserve digit spelling

Bengali AI reports exact text and digit-value agreement separately.
Converting an identifier to an integer loses leading zeroes. Translating
digits before scoring can hide a change of script.

| Reference | Reading | Expected interpretation |
| --- | --- | --- |
| ০১২৩ | ০১২৩ | Exact |
| ০১২৩ | 0123 | Same decimal sequence, different script |
| ০১২৩ | ১২৩ | Missing leading zero |
| ৫০০ | ৫৫০ | Changed value |

Use [the paired scoring check](../eval/test_handwriting_schedule.py)
as a starting point. For a new rule, add its failing example first.
Keep the original string available even if a caller requests an ASCII
display. Revisit display policy with Reader before any change.

```bash
PYTHONPATH="$PWD/eval" python3 -B -m unittest eval.test_handwriting_schedule
```

## 18 December 2026 · Keep the current models

The [handwriting comparison](../results/BONG76.md) had no exact pages.
The [printed boundary trial](../results/PARTITION89.md) merged previously
correct code pairs. Keep these candidates offline. Reopen with new
independent evidence under the [acceptance proposal](ACCEPTANCE.md).
Retain the previous model, preprocessing and scorer as the rollback set.
