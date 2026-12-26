# Bengali AI roadmap

**First product goal** is a verifiable reading of a printed Bangla and
English page through Document Reader. In both digidoc and DataMesh a
user should be able to select a word, see the source ink and distinguish the original text from a suggested
correction. Preserve Bengali and ASCII digits, leading zeroes, punctuation
and reading order. Reader reports incomplete or uncertain readings.
Only digidoc sets quality thresholds, flags pages and decides verdicts.
DataMesh owns storage, permissions and filtered search for its users.

The proposed sequence starts with printed pages because they let us
check every word against its location. Handwriting, table extraction,
Bangla language quality and GPU speed can improve in parallel. Existing
models and application routes stay unchanged.

**Proposed pilot test** · On at least 500 new printed pages, require
99% of words correct and correctly placed, 95% of pages completely
correct and zero unflagged numeric errors. The [acceptance proposal](ACCEPTANCE.md)
defines the denominators, owner decisions and stopping rules. No
current study qualifies as that test.

The [work plan](WORK-PLAN.md) breaks the milestones below into phases
and session-sized work packages.

The [AI Lab implementation plan](AI-LAB.md) maps ten delivery areas to
their dependencies, dashboard views, worker benchmarks and optional
Paperclip pilot.

## Priorities after Real 119

The [issue-driven batch](ISSUE-BATCH.md) verified intake, server
measurements and offline training inputs. Review the
[coverage gaps](../results/LAB-BATCH-1226.md) before requesting new
evidence. The [error review](../results/ERROR-01.md) suggests checking
segmentation on independent pages when cleared.

The [Quality 02 diagnostic](../results/QUALITY-02.md) ruled out the
tested combination of reliability maps. The virtual scanner and local
queue monitor now have working prototypes. The next evidence decision
is clearance for paired real captures and physical scanner calibration.


**Start with the existing collection.** The [Document Factory plan](DOCUMENT-FACTORY.md)
records ten datasets and 88,494 PDF pages before deduplication. The
first [work package](WORK-PLAN.md#phase-5-preparation) reconciled
source counts. Resolve rights and prior-use restrictions before the second
package measures which eligible pages have usable Bengali text. Use those findings to target new collection.

| Proposed window | Deliverable | What determines the next step |
| --- | --- | --- |
| Weeks 1–2 | Private catalogue, PDF text audit and gaps by document type | Identify cleared sources with verified text or prioritize annotation and collection of matching originals and scans. |
| Weeks 3–4 | One owner-selected feasibility study | [Hybrid 01](../results/HYBRID-01.md) reconciled all four development readers and passed the reference-assisted gate. The [Selector 01 replay](../results/SELECTOR-01.md) failed. Keep the current reader and identify separate cleared sources before a new study. |
| Weeks 5–8 | One controlled improvement on separate real sources | Test selective routing if errors complement each other, or calibrated augmentation if physical capture is limiting. Stop after the reviewed comparison. |
| Weeks 9–12 | Whole-page evidence and readiness review | Proceed to supervised qualification only with an eligible package. Defer the sealed pilot until all prerequisites pass. |

These windows are estimates. Each experiment needs a separate request,
a locked protocol and independent review. The first fresh-page comparison
should use never-online material because the development books may have
appeared in model training.

On the same 91 development pages, the frozen `syllable-27` read 77.23%
of words and 214 of 298 numbers. The lab-only PaddleOCR base read 93.53%
and 253. Four-bit Muse Glimmer 1.5 read 92.15% and 228, falling 19 numbers
short of the study target. These scores measure recognition on supplied
lines. Muse returned no word positions. [Real 119](../results/REAL119.md)

### Proposed sequence for printed OCR

| When | Owner and deliverable | Decision |
| --- | --- | --- |
| Candidate screening | Bengali AI reviews saved outputs for original text, native word positions and scores. Record which packages can supply all three. | Keep text-only models as research comparisons. If none qualify, prioritize finding an eligible reader with native evidence for the product. |
| Fresh-page study | Owner supplies cleared, never-online material. Bengali AI prepares a private development set with checked words, numbers, reading order and locations. Include mixed scripts, leading zeroes and columns. | Lock a protocol and source split before inference. Keep training sources, the 39 test books and the future pilot set separate. Stop if rights or references are incomplete. |
| Compare readers | Run approved offline candidates and the frozen control once on identical line crops. Report exact words and numbers, extra readings and failures by document. Independently review the score. | Set thresholds for this new set before the run. Advance only on a word gain with numeric and extra-reading safeguards met. If the gain disappears, inspect failures before spending GPU time on training. |
| Improve one weakness | If number recognition limits a promising reader, compare one licensed fine-tune with its untouched parent on separate sources. A supported FP8 or full-precision comparison is an alternative study with the same controls. | Require more exact numbers without losing words or adding false numbers. Confirm on fresh sources before changing the baseline. |
| Verify whole pages | Document Reader and Bengali AI compare supplied crops with full-page processing on development scans. Count joined columns, missed lines, wrong locations, silent number errors and review workload. | Fix page preparation first if correct crops fail on full pages. Require traceable original words and caller-visible review for uncertain fields before qualification. [Prep 115](../results/PREP115.md) |
| Qualify and test | Owner approves one eligible package. Gateway and Reader verify both caller identities, evidence, real usage, budgets and rollback in a supervised trial. Then run the sealed pilot once under agreed rules. | Stop on any failed requirement. An independent review of all [acceptance checks](ACCEPTANCE.md) precedes a separate owner decision on activation. |

### Parallel priorities

1. **Handwriting** · When resumed, compare with stock v1 on complete
   pages from new writers. The ensemble reached 20.84% grapheme error
   after margin changes, with zero exact pages out of 111. Track omitted
   lines and digit changes alongside the proposed goal of under 10%
   grapheme error. [Margins 88](../results/MARGINS88.md)
2. **Tables and extraction** · Verify cell anchors, spans and empty
   cells before extracting facts. Require the right source role and
   abstention on missing or conflicting evidence.
3. **GPU work** · Check reservations before each offline job. Record
   throughput, memory and elapsed time for the same inputs alongside
   quality. Scale only after a reviewed single comparison.

## Order of work

| Stage | Demonstration that moves us forward | Status on 26 December 2026 |
| --- | --- | --- |
| 1. Establish trustworthy baselines | Reconstruct source splits, count omissions and verify results independently. | Completed for the current comparisons. Some real handwriting labels remain disputed. |
| 2. Read and locate printed words | Preserve whole identifiers, reading order and source coordinates across page formats. | Active. Script changes still slip past high scores. |
| 3. Exercise one approved model through Gateway | Show native evidence, real usage and rollback for both caller identities. | Waiting for an eligible package and owner approval. |
| 4. Extend coverage | Read complete handwritten pages and tables, including missed lines and empty cells. | Parallel research. No handwriting page winner over stock v1. |
| 5. Extract verifiable facts in Bangla | Show the source location and role for every copied field, abstain on conflict and leave absent fields empty. | Parallel research. Wrong-role quotations remain a problem. |

A faster model still has to pass the same reading, position and evidence
checks. Keep the original reading available to both callers.

## What we can demonstrate today

| Area | Measured result | What still goes wrong |
| --- | --- | --- |
| [Printed lines](../results/OCR-GPU-TRIALS.md) | The printed base matched 245 of 256 lines after normalization (64 strings, four renderings) at 44.64 lines/s on one L40S at batch 16. | All 11 errors involved mixed scripts. Nine changed the digit sequence even after script conversion. |
| [Word evidence](../results/PRINTED-SCRATCH.md) | Adding 60,000 new strings raised development accuracy from 4,480 to 4,700 of 4,736 located and correctly read words. | The [independent study](../results/PRINTED-EVIDENCE.md) yielded 61 of 64 clear lines and no correct faint lines. [Fitted line scores](../results/PRINTED-CONFIDENCE.md) still assigned ≥0.99 to a blank. |
| [Mixed numerals](../results/PRINTED-NUMERALS.md) | Mixed-script practice improved exact mixed words by 15.82 percentage points over single-script practice across three paired seeds. | Every model split 1,432 of 4,096 numbers. [Extra Latin weight](../results/PRINTED-RETENTION.md) reduced Latin-to-digit losses from 11/13/17 to 0/3/3. It still misread letters inside numbers. |
| [Identifiers with letters](../results/PRINTED-ALPHA.md) | Practicing one letter in a number raised exact readings of both multi-letter variants from 53.66% to 82.80% across three paired fits. | Each fit lost two to five ordinary lines and three digit sequences on the earlier panel. The new fields each contained one known identifier. |
| [Font variation](../results/PRINTED-TYPOGRAPHY.md) | Changing the Latin face on half the new training codes increased source-weighted mixed-code accuracy from 88.09% to 95.56%. | Noto Sans and Serif both regressed. Most numeric gains were on Lato. The study supplied the field boundaries. |
| [Reader code areas](../results/READER-FIELDS.md) | Suppressing internal cuts in known one-value rectangles raised exact mixed-trained reads from 3,019–3,028 to 4,083–4,091 of 4,096. | Every two-code control was merged. Agreement on all returned fragments still left 380 of 1,064 split fields per mixed model unresolved. |
| [Spacing](../results/PRINTED-LINE-CONTEXT.md) | Measuring gaps relative to the line improved fully correct lines from 1,942 to 2,649 of 4,608 with the same recognizer. | Only 51 of 960 unevenly spaced lines were correct. Every method had [errors above a 0.99 score](../results/SPACING-CONFIDENCE.md). |
| [Separating codes](../results/PRINT-TRACKING.md) | With context and varied digit spacing, joins fell from 55 to eight of 512 pairs. On [fresh ordinary lines](../results/PRINT-SPACING59-RESULTS.md), varying word spacing gained 238 correct partitions. | Compact layouts lost 61 of 1,024 correct partitions. Six genuine pairs merged after every reader had previously read both codes correctly. |
| [Reader page placement](../results/READER-RECEIPT-PAGES.md) | On 96 synthetic receipts with known rotations, Reader found 768 of 768 lines. The scratch model read and placed 2,930 of 2,976 words correctly. | Only 58 receipts were fully correct. Versions and JSON came from an offline harness. No native service or usage receipt. |
| [New page layouts](../results/PAGES104.md) | On 48 invented pages in four new one-column layouts, Reader found 540 of 540 lines. The scratch model read and placed 1,881 of 1,889 words from the original and 1,880 from a JPEG copy at quality 78. All 408 numeric words were exact in both. | Only 41 and 40 pages were complete. A sans `j` read as `i` and one reph conjunct caused every error, with raw scores up to 1.00. Clean renderings, single-script numbers and no letters in codes. |
| [Harder numbers on those layouts](../results/PAGES105.md) | On the same 48 pages every unchanged control number and ordinary word read as before. With a script switch or letters in a code, 355 of 408 numeric words were exact from the original and 358 from the JPEG copy. Every word was located and none was split. | 36 and 35 of 48 pages carried a silent numeric error. All 74 wrong switched tokens exchanged Bengali and ASCII zero or ASCII 8 and Bengali ৪. Letters lost their case or became a hyphen or zero. 36 of 103 wrong readings scored at least 0.95. |
| [Referring risky numbers](../results/PAGES106.md) | On 48 new pages a rule that reads only the emitted text referred 26 of 48 wrong numeric words and 21 of 360 correct ones. A broader rule referred 30 wrong and 205 correct. The earlier token results repeated. | 20 and 18 of 48 pages still carried a silent numeric error. 18 wrong readings had one digit script and no letter, so no text rule can see them. The cost of the lower-case and capital O rule was not measurable. |
| [Harder captures of those pages](../results/PAGES107.md) | JPEG at quality 48, weak contrast and pixel noise each cost at most three of 1,889 words and no number on the 48 Pages 104 pages. Reader found all 540 lines in every arm. | A 1.2-pixel blur left 1,672 words and six complete pages, with a silent numeric error on 35 of 48. Commas became full stops 42 times. A combined scan arm kept 1,845 words and 25 complete pages. 91 of 201 wrong words under blur scored at least 0.95. |
| [Blur tolerance](../results/PAGES108.md) | On the same 48 pages the reader kept 1,872 of 1,889 words and 406 of 408 numbers up to a 0.8-pixel blur. Reader found all 540 lines at every strength. | At 1.0 pixel 27 of 48 pages carried a silent numeric error while 96.19% of words were still exact. A comma became a full stop 31 times. At 1.6 pixels 891 words survived. Small and serif regular type failed first. |
| [Referring blurred pages](../results/PAGES109.md) | On 48 new pages a sharpness measure fixed in advance referred all 96 pages blurred by 1.1 or 1.3 pixels, covering their 69 pages with a numeric error, and none of 288 sharp, compressed, noisy, scanned or lightly blurred pages. | At 0.9 pixel it caught three of 15 pages with a numeric error. It reads bold type as less sharp than regular type, and regular type fails first. Seven scan pages with a numeric error passed. One clean identifier was split in every arm. |
| [A blur measure free of stroke weight](../results/PAGES110.md) | On 48 new pages a blur measure fixed in advance, with its wider threshold, referred all 56 pages that had a numeric error across ten captures and no page in the four sharp arms. It met both lines set before the read. | It also referred 146 of 424 pages without a numeric error, 98 of them complete. The tighter threshold caught one of five error pages in a noisy, compressed scan. Serif regular type failed from 0.75 pixel while sans regular barely failed, and a blur measure cannot tell them apart. |
| [Training on blurred lines](../results/BLUR111.md) | Three fits of the unchanged printed recipe with half the training lines blurred had 9, 2 and 3 pages with a numeric error on 144 blurred test pages. Their three controls had 52, 22 and 52. No sharp number was lost. | Two blur fits read 90 and 85 fewer sharp words than their controls and one lost 15 development words, so the recipe failed the lines fixed in advance. One Bengali word form swings from 4 to 105 correct readings of 105 between fits, and two blur fits read some capitals as lower case. Keep the frozen reader. |
| [PaddleOCR v1 on printed line crops](../results/V1LINES112.md) | On the same 5,400 locked crops PaddleOCR v1's text hardly changed with blur: 1,848 words read on the original and 1,821 at a 1.25-pixel blur, where the scratch reader fell from 1,936 to 1,655. | It read 95.23% of sharp words and 82.52% of sharp numbers and had 122 knee pages with a numeric error against the scratch reader's 52. It wrote 46 of 73 missed numbers in ASCII digits where the page had Bengali digits. Not worth word evidence for printed pages. Lab-only run under a licence exception. |
| [Sharp pages after blur training](../results/SHARP113.md) | On 96 new sharp pages with 1,174 word forms, six blur fits read 67 fewer ordinary words than their six controls out of 54,846 and one more number. On blurred copies their pages with a numeric error fell from 143 to 15 and at least halved in every seed. All three lines fixed in advance were met. | The blur fits confuse the case of letters such as `x`, `S` and `O` more often, 3 to 19 times each against none to seven. One generator, four type styles and synthetic blur. Worth a test on real scans, and the frozen reader stays until then. |
| [Real scans after blur training](../results/REAL114.md) | On 693 scored pages of real scanned Bangla books the frozen reader read 60.65% of word tokens; books ranged from 25.73% to 96.47%. All thirteen models read the same 20,235 blind crops once. | The blur fits read 30,918 fewer words, 819 fewer numbers and 127,102 fewer matched characters than their controls over six seeds; the line fixed in advance was not met and the frozen reader stays. 329 of 1,022 pages were set aside by the fixed rule, and the typefaces are not the reader's training typefaces. |
| [Reader page preparation on real scans](../results/PREP115.md) | On all 1,159 pages of both splits the pinned Reader prepared 56.2% without error, and when it prepares a page every band becomes a crop. | 43.8% of pages fail — 410 collapse a band over 256 pixels (tallest 1,787), 98 produce no bands; only 13.9% have bands usable under the fixed definition. The segmenter matches the transcript within 1 line on 50.3% of pages. The finding goes to the Reader project as a question. |
| [Same-shape capitals after blur training](../results/C116.md) | The training stages were rebuilt with more same-shape capitals and small letters and six new fits tested on a new 96-page panel carrying those letters. The three augmented blur fits made 135 case-only errors on the same-shape letters against their controls' 13 and lost 170 of 27,477 sharp ordinary words (0.62%); the blur gain held, pages with a numeric error under blur falling from 65 to 6 and halved in every seed. | Two of the three lines fixed in advance were not met — the case errors were not removed and sharp reading was lost — so the augmentation is not kept and the frozen reader stays. Every case-only error fell on the same-shape letters. The augmented controls read the panel's case almost perfectly (0, 0 and 13 errors): the case mix is learnable without blur, and blur is what breaks it. |
| [The wide blur rule on real scans](../results/W117.md) | On Real 114's 693 scored pages and its stored frozen-reader reading — CPU only, no model runs — the unchanged Pages 110 `wide` rule (refer a page below 565 steepness) was tested for transfer to real scans. It referred 42 of the 653 pages carrying a numeric error and none of the 40 without one. | The coverage line was not met and the threshold does not transfer: real scans are sharp to the measure (median steepness 996), so most real-scan numeric errors are not blur damage. The rule is precise — every referred page carries an error, in four soft books — but its recall is 6.4%. No referral rule is proposed from it and the frozen reader stays. |
| [Template extraction](../results/READER-FIELDS92.md) | On the same receipts, all 219 observed fields were correct. None of 36 absent roles produced a false observation. | Reader withheld 33 present fields. Optional amount checks raised 31 issues on correct totals. No wrong observed total tested sensitivity. |
| [Reader file formats](../results/READER-FORMATS.md) | Across 32 invented pages, 29 were fully correct from PNG, JPEG and TIFF and 30 from PDF. | Eleven of 384 numbers were wrong. Eight had word and line scores of at least 0.99. The same 32 pages were encoded four ways. |
| [JPEG on printed amounts](../results/CAPTURES83.md) | Exact amount readings fell from 97.61% before compression to 95.17% at quality 78 and 85.75% at 48. | At quality 78 all three readers agreed at 0.99 or above on 60 wrong amounts. Preserve the original for review. |
| [Handwriting](../results/OCR-VERIFIED-TRAINING.md) | On 499 prepared development lines, v1 improved from 488 to 447 grapheme edits after rehearsal. | One folder explains 39 of 41 fewer edits. On [75 lines with less wording overlap](../results/BN-UNUSED-PAGES.md), the same adapter made 88 edits against v1’s 83. On [111 real pages](../results/BONGABDO-SEVEN.md), stock v1 led seven models with both fixed layouts. With v5 it made 32.91% grapheme errors and no page was exact. |
| [Internal handwriting lines](../results/HAND-VARIATION.md) | The three-model ensemble with a character prior and both training changes read 191 of 564 less familiar lines exactly. | The primary greedy training comparison was inconclusive and only 46 of 75 digit sequences were exact with that ensemble. |
| [Handwritten numbers](../results/HAND-NUMBERS.md) | Across three paired fits, varying paper, contrast and size raised four-view exactness from 3.39% to 71.40% on 570 new forms. | The varied models gave high-scoring, false readings on 143 of 672 unrelated field observations. [Training a filter](../results/HAND-ROUTING.md) reduced false mixed-field reads but also withheld correct numbers. |
| [Short fields](../results/OCR-FIELD-CONTRAST.md) | Replacing 256 blank controls with printed fields in full v1 training turned eight of 13 omissions into exact answers. | Five small readings were wrong. Three more blank inputs produced text. With [vision adaptation](../results/OCR-V1-VISION.md) ten small omissions disappeared, but only four became correct. [Removing stray marks](../results/BPS-MARK-SENSITIVITY.md) lost four exact handwritten fields. |
| [Tables](../results/OCR-GRID-RECOGNITION.md) | On 28 synthetic tables the alternate crops improved exact lines from 32 to 138 of 241 and complete tables from zero to 11. | Calls rose from 119 to 201. Eight tilted or surrounded tables remained unresolved and nine correctly structured tables had reading errors. |
| [Handwriting on full scans](../results/HAND67.md) | On 31 fully labeled internal pages, automatic v5 crops raised grapheme error from 5.46% to 6.94%. | No page was exact even with known boxes. Missed and extra regions matter as well as transcription. |
| [Learned handwriting detector](../results/HAND74.md) | It found every line in order on 28 of 33 internal scans, up from 15 with v5. | The primary page error reduction is uncertain. Exact lines fell from 289 to 251 of 702. On [111 Bongabdo pages](../results/BONG76.md), the same reader with the new layout reduced grapheme errors from 34.22% to 21.17%. Most pages worsened. |
| [Handwriting margins](../results/MARGINS88.md) | On those same 111 scans, learned margins cut grapheme errors from 21.17% to 20.84%. They improved 63 pages and worsened 36. | One line exceeded the width limit and 31 pages changed digit sequences. No complete page was correct. |
| [Closed cells](../results/GRID62.md) | On 128 tilted, flat and surrounded table views, the new detector covered all 1,184 cells and increased complete readings from 11 to 44. | Every failed page had a mixed-script number error. The same 11 sources passed across all four views. Two of 16 blank controls produced text. |
| [Mixed digits in tables](../results/GRID69.md) | Complete readings rose from 130 to 356 of 384 on the same 32 sources with three matched seeds. | The 28 remaining failures comprise 22 Latin omissions and six repeated numeric splits. Two ruled blanks still produced text. |
| [Bangla language model](../results/GEMMA-GPU-20261217.md) | In a [new 96-receipt comparison](../results/RECEIPT-CHAIN.md), Google and Comptech Gemma were exact on 81 and 77 original texts, then 77 and 74 OCR texts. | Even on clean text they filled 15 and 19 of 36 absent fields using unique quotations from the wrong roles. |
| [Field roles](../results/GEMMA-ROLES.md) | On 96 receipt pairs, explicit roles improved Google from 36 to 48 correct pairs and Comptech from 36 to 45. | Every cited claim had a source, but both models filled absent fields and copied extra characters. Only one of 16 conflict pairs was fully correct for each cited run. |
| [Selecting lines](../results/GEMMA-LINE-ROLES.md) | The deterministic parser got all four versions right for 46 of 60 receipts. Detailed instructions yielded 29 for Google and one for Comptech. | Comptech wrapped 196 of 240 detailed replies in Markdown. Even inside the replies, 139 of 360 unsupported decisions pointed to a real but ineligible line. |
| [Native JSON](../results/GEMMA-GUARD.md) | All Comptech schema outputs parsed. On a [matched subset](../results/CLAUDE-SCHEMA.md) of 30 sources, local rules passed 18 groups, Sonnet 17, Google 11, Comptech eight and Haiku three. | In 200 cases requiring abstention, those methods asserted a line 22, 14, 47, 78 and 137 times respectively. Only invented text was used. |
| [Learning line roles](../results/ROLE71.md) | On new receipt wording the learned ensemble passed 13/96 four-page groups, the rules three, Google 22 and Comptech 14. | The ensemble removed 134 false claims and introduced 82. It made more mistakes on conflicts and duplicate current claims. |
| [Reader and Gateway](../results/READER-BODY-PROBE.md) | Both caller identities passed the signed local exercise with scripted answers. The [response inventory](READER-NATIVE-SHAPES.md) separates envelope acceptance, usage and content validation. | No approved private vision release. Neither PaddleOCR checkpoint supplies the required scored word positions. |
| [Amount assignment](../results/READER-ROLE99.md) | Reversing both label channels silently assigned 24 of 24 distinct amounts to the other role. Each numeric comparison agreed. | Known row bounds withheld all 24. Check form revision, missing fields and caller review independently. |

On [six Reader pages](../results/OCR-LAYOUT-AND-LOAD.md), the base
model made eight mixed-line edits across ten lines with whole-page input.
With the 28 supplied line crops it made none on mixed lines and no
Bangla or English edits. This isolates recognition on known boundaries.
The model still supplied no scored word positions.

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
  words with scores and the requested crop version in strict JSON.
  Check server-measured usage in the Gateway response and each crop
  receipt. Test blanks, omissions, repeats and wrong versions.
  [Plain text and line polygons](../results/OCR-SPOTTING.md) remain
  useful benchmarks. Never infer missing word positions or invent scores.
* **Research now** · Use fresh invented lines to test narrow spacing,
  weak contrast and background noise independently. Measure location
  and reading errors together and charge every false reading on a blank.
  Keep the [independent line test](../results/PRINTED-EVIDENCE.md)
  separate from the page-level release set. Compare raw confidence
  against matched words and account for missed words outside those bins.
  The [numeral study](../results/PRINTED-NUMERALS.md) holds digit values,
  punctuation and training exposure fixed while changing script switches.
  Reader independently reproduced the splits. Comparing glyphs with
  source pixels suggested a correct answer for 138 of 403 located
  mixed-word errors on the parent and none of the remaining mixed-word
  errors after mixed training. Keep suggestions separate from the
  original evidence. The [known-rectangle trial](../results/READER-FIELDS.md)
  recovered nearly all split identifiers but merged every two-code
  control. [Training on both cases](../results/PRINT-TRACKING.md)
  improved placed words by 1.20 points. [Varying ordinary spaces](../results/PRINT-SPACING59-RESULTS.md)
  recovered more narrow and uneven lines. [Local gap comparisons](../results/SPACING78.md)
  added 43 exact compact lines and 153 exact ordinary lines overall
  but joined six previously correct pairs. [Scoring all spaces
  jointly](../results/PARTITION89.md) improved ordinary partitions
  by 3.96 points on another panel. It lost eight previously correct
  single codes and ten pairs. Include both kinds of loss alongside
  page gains. [Checking twelve readings](../results/REVIEW81.md)
  left 53 numeric errors unflagged on 27 bands. A [separate estimate
  of numeric regions](../results/SUPPORT91.md) reduced errors from 35
  to 15 on a fresh panel but lost 96 correct automatic pages.
  [Two whole-field readers](../results/VERIFY96.md) confirmed 8,556
  of 9,216 amount attempts. They still offered numbers on five code
  images. A [separate letter detector](../results/LETTER100.md)
  blocked 164 of 200 false offers on one-letter codes but also lost
  seven correct numbers. Both captures of three codes fooled all six
  OCR readers at scores of at least 0.99. Check the intended field
  type and source occurrence independently of recognition scores.
  Keep the full reading separate from suggestions or referrals.
  [Extra Latin practice](../results/PRINTED-RETENTION.md) helped
  retain ordinary words. [Single-letter training](../results/PRINTED-ALPHA.md)
  improved recognition of multi-letter codes. Compare [typefaces and
  nearby digit shapes](../results/TYPE63-FIELDS.md) on new fields, checking that ordinary readings are
  preserved. Keep visually ambiguous pairs separate.
* Start with printed pages. Reader now supports offline rendering of
  PDF, JPEG and TIFF samples. The four-format study verified the
  coordinate path but missed edited digits on two of eight script-switch
  pairs in every format. Test unknown orientations and more complex
  layouts. Keep actual model results separate from scripted checks.
* [Compare both scoring ledgers](../results/READER-PILOT90.md)
  before aggregating a pilot. Resolve the definition of numeric text
  and the treatment of signs beside a field. Preserve line-only claims,
  exact review areas and partial usage on rejections.

**Exit test** · Before examining release results, agree with each caller
on the reference set, position tolerance, minimum accuracy and budgets.
Match words one to one on held-out mixed pages. Divide words that are
both correctly read and correctly located in the original by all reference
words, including those on failed pages. Also report extra words, script
changes, wrong digits and missing pages. Keep any route that fails the
evidence contract disabled.

### 3. Qualify one private route · waiting for a candidate

* **Owner and Bengali AI** select an exact eligible vision release and
  lock. Get owner authorization before downloading, transferring or
  evaluating it offline. Gateway requires approved Apache 2.0 or MIT
  weights. Both OCR checkpoints and their derivatives remain offline.
  The staged Gemma packages have separate release issues. The verified
  Qwen text control has no approval for vision use or transfer.
  Reader proposes Qwen3.5-4B as one possible comparison and
  Tesseract `tessdata_best` with `ben+eng` as an independent baseline.
  Each needs its own eligibility and approval checks. Keep each
  engine’s original scores, word positions and text together. Never
  assign one engine’s scores or boxes to another engine’s suggestions.
* **Gateway and Reader** can exercise signed calls, per-page budgets,
  cancellations, receipts and independent revocation with synthetic data.
  Preserve durable records of these checks. In the [offline receipt
  replay](../results/READER-BUDGET103.md), all 96 eight-line pages
  fit the ten-call development limit in empty windows. None fit
  the three-call sample. Budget every crop before the first request,
  keep both applications separate and verify actual usage on a
  native trial. In parallel, **Bengali AI
  and Gateway** check the approved package’s actual model-list, chat and
  usage response fields, offline processor and template, image digest,
  serving identity and evidence contract. Bind both sets of evidence to
  the proposed release. Rule out direct and hosted fallbacks.
* After both checks and separate approval for a one-card trial,
  reserve one idle GPU by UUID and test invented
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
  The [branch comparison](../results/OCR-VISION-ABLATION.md) found
  that visual updates helped the printed parent read handwriting.
  Joint adaptation lost six printed lines.
  [On v1](../results/OCR-V1-VISION.md), adapting vision also cost three
  printed lines and four BN lines while recovering three BPS composites. [Adding margins](../results/BN-DEVELOPMENT-LAYOUT.md) cost
  three position matches, and [batch order](../results/BN-ORDER-CONTROLS.md)
  changed 13 readings with identical input pixels.
* Test whether handwritten numeral examples improve the same short
  fields with matched examples and updates. Measure GPU time separately.
  Check digit value and script independently. Train a [digit-only recognizer](../finetune/hand_numbers/MODEL.md)
  from scratch and count every missed number, invented blank reading
  and nonempty answer on unrelated ink. Use the [570 additional forms](../results/HAND-NUMBER-PROTOCOL.md)
  for evaluation only. Measure [referrals and false readings](../finetune/hand_numbers/ROUTING.md)
  on matched positives and distractors, including a single letter mixed
  into a number. [Ink-centered resizing with paper-colored padding](../results/HAND-PADDING.md)
  raised exact readings of small fields from 763 to 1,679 of 1,722,
  while the intruder classifier at 0.99 passed 24 mixed fields,
  up from four. Check both outcomes on new sheets before any change.
  In a separate [line study](../finetune/hand_lines/DATA.md)
  reserve eight training folders and distinguish familiar wording.
  [Reordering left vowels](../results/HAND-LINES.md) reduced conjunct
  recall by 1.55 points on 564 less familiar lines. Keep logical order
  and compare [fixed decoding](../results/HAND-BEAM.md) on full
  [source pages](../finetune/hand_lines/PAGE67.md) against prepared lines.
  [Learning the four crop edges](../results/MARGINS79.md) saved 58
  grapheme edits and recovered 62 net correct lines inside detector
  training. The [separate transfer comparison](../results/MARGINS88.md)
  improved the average with a fixed set of detections. It lost support
  on one line. A [width check on the training archive](../results/GUARD97.md)
  kept all original coverage and saved 53 edits against unchanged boxes.
  On [33 scans excluded from fitting](../results/GUARD98.md), that
  rule gained one match while losing 14 correct conjuncts. [Comparing
  the same 697 detections](../results/PAIRED101.md) showed a loss of
  13–15 conjuncts across optimal alignments with the prior. With
  [identical source content](../results/COMMON102.md), changing the
  transform accounted for 27 of the 31 individual losses in the
  ordered comparison. Test sampling and placement on training pages
  with unchanged word content.
  The [longer character model](../results/RERANK82.md) recovered 14
  complete lines but lost 16. Of 564 lines only 266 had an exact
  answer among the sixteen candidates. [Adding alternatives from
  individual readers](../results/POOL95.md) raised that count to 314.
  Whole-line scoring selected just one of the 48 newly available
  exact readings and lost five net conjuncts. Prioritize the visual model
  and measure how many correct alternatives survive decoding.
  [Learned vertical weighting](../results/HEIGHT85.md) lost seven net
  exact lines and 29 correct conjuncts across three matched fits.
  Retain the original height reduction for the next comparison.
  [Token probabilities](../results/OCR-TOKEN-DIAGNOSTIC.md) missed
  wrong values even at 0.99. Report risk at each coverage level by
  document type before deciding whether to propose a review rule.
* Preserve cell ownership, spans, repeated values and empty cells while
  testing tilted grids and surrounding text on new tables. Compare both
  calls per page and complete tables at the same budget. Give Reader
  reproducible geometry findings before proposing any service change.

### 5. Extract facts and improve Bangladeshi Bangla · parallel research

* Score the original OCR reading, any suggested correction and the
  extracted value separately. Require one identifiable source
  occurrence with its position and role. The same value may appear in
  more than one cell. Missing values should stay absent. Include
  distractor dates, names, prices, ambiguous labels and noisy text.
* Report schema failures and false fills alongside exact documents.
  Compare with deterministic extraction and account for review volume.
  The [matched JSON study](../results/GEMMA-GUARD.md) found that
  making a response parse can also expose unsupported claims. Test a
  separate source-role check on independently written examples. Track
  unique answers omitted as well as false claims prevented.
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
[Graph decoding](../results/OCR-VARLEN.md) increased throughput by
23.57% on 499 handwritten lines and 25.77% on 128 printed lines with
identical outputs in two sweeps. Packing the vision computation changed
two printed numbers. Preserve stock vision as the reference.
[Graphing the entire greedy step](../results/OCR-GREEDY.md) added
0.82% and 3.00% respectively with exact returned token parity.
Delaying completion checks until every eighth step slowed both panels.
[Preparing the next batch](../results/OCR-LOOKAHEAD.md) overlapped
generation and increased offline throughput by 8.20% on handwriting
and 5.30% on print. The print p95 batch time rose by 0.89 ms.
Strict training with input prefetch preserved all 1,316 readings on the
development probes. With a [separate fixed batch schedule](../results/OCR-PACKED-TRAINING.md),
reusing frozen visual features improved training throughput by 30.6%
with identical learned tensors. Budget another 9.6 GiB of GPU memory.
At least four comparable runs need to share the verification cost at
these timings. This option cannot be used while updating vision weights.

[Compiled search](../results/HAND-BEAM-TIMING.md) reproduced all
151,632 returned paths in 18 CPU passes. [Bounding the search](../results/ENSEMBLE68.md)
for the ensemble alone matched all 16 ranks and saved time in 11 of
12 four-thread rounds. [CUDA graph replay](../results/CRNN70.md) saved
54 ms per 702 lines for a single model in a separate GPU comparison.
In a [combined three-reader trial](../results/TRIPLE77.md) starting
CPU decoding at each completed GPU batch lifted throughput from 610
to 858 prepared lines/s across 702 inputs. All 12 pairs favored
overlap. In the next [matched comparison](../results/STREAMS84.md),
alternating batches across two streams on the same card raised
throughput from 856 to 1,000 lines/s with identical model outputs.
Both studies exclude file handling, layout and service costs.
With the FP32 verification digest inside the timer, [four reusable
host slots](../results/RING87.md) retained 99.60% of paired throughput
and cut pinned staging memory from 255.86 to 67.88 MiB. All 128
passes matched. The saving is on the host, with unchanged GPU
reservation and transfer volume.

**Next decision for the owner** is which eligible vision package, if
any, to authorize for offline evaluation. Production error tolerances,
review capacity and page budgets are still open. Research continues
independently. No production service level, rollout date or model
approval is implied by these benchmarks.

## Coordination references

Document Reader owns the application evidence. See its `docs/roadmap.md`
at `0912773`, `docs/plan-9.md` at `df1a91b`, `docs/plan-10.md` at
`eed69f5`, `bench/fields/advice.md` at `22d1667` and `docs/plan-12.md`
at `ba55006`. Its printed review, amount and navigation checks are in
`docs/plan-13.md` through `docs/plan-17.md` at `704f612`.

* Keep the original lossless image for review when available. Reader's
  `bench/amounts/captures.md` reports 85 warnings on 576 correct
  readings, rising to 426 after one JPEG pass at quality 78 on the
  reference build. Those are review requests on supplied text.
  [Our capture comparison](../results/CAPTURES83.md) counts recognition
  errors on separate inputs. Report both costs separately.
* Preserve the original line, individual word coordinates, warning
  regions and usage receipts. Keep the [two numeric counts](../results/READER-PILOT90.md)
  separate until callers agree how to treat detached signs and numeric
  symbols. A [correct amount](../results/READER-ROLE99.md) can still
  belong to another row. An [apparent number](../results/LETTER100.md)
  can be a code containing letters.
* AI Gateway owns transport, identity and limits. Its
  `docs/comptech/plan-document-reader.md` at `fd8ddc6abb` records a
  signed test with scripted responses. The [model evidence](MODEL-OPERATIONS.md#gateway-eligibility)
  for a real trial still requires an approved package, native responses
  and verified usage. Keep the existing routes unchanged.
