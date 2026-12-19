# Results

## Offline L40S evaluation · 17–18 December 2026

**Keep the existing model routes.** The trials used local inference in
network-disabled containers. Neither an adapter nor a serving change has
been promoted. Keep raw predictions and model artifacts in private lab
storage. See [model operations](../docs/MODEL-OPERATIONS.md) for release
requirements and the [runtime guide](../docs/OCR-BENCH.md) for reproduction.
The [roadmap](../docs/ROADMAP.md) links these findings to product decisions.
The [offline test inventory](CHECKS103.md) records the regression checks,
their separate Python environments and the exceptions to test discovery.

| Question | Evidence |
| --- | --- |
| Which handwriting examples are reliable? | [Source-page audit](BN-CROP-AUDIT.md) verifies 13,571 crop origins and identifies a leak into the historical training set. [Reconstruction](BN-WRITER9-SENSITIVITY.md) explains 13 empty answers. The [BPS glyph audit](BPS-GLYPH-AUDIT.md) identifies four compromised training sheets. [Numeral inspection](BPS-TRAINING-QUALITY.md) measures how often marks recur. [Paired removal](BPS-MARK-SENSITIVITY.md) isolates 13 detached components. |
| Does changing Bengali sign order help? | [Six original handwriting models](HAND-LINES.md) tied on aggregate grapheme error across 702 internal lines. Moving vowel signs reduced conjunct recall. |
| Can better decoding recover handwriting? | [Beam search and a character prior](HAND-BEAM.md) reduced ensemble edits from 1,912 to 1,423 on 564 less familiar lines. [Compiled CPU replay](HAND-BEAM-TIMING.md) was 8.16× faster with identical paths. |
| Does varying handwritten shapes and strokes help? | [Twelve matched fits](HAND-VARIATION.md) gave an inconclusive primary change. With the ensemble and prior the combined changes saved 80 edits. The [full-page comparison](HAND67.md) found 290 additional edits with v5 crops on the 31 fully labeled scans. |
| Can a network learn which part of a line to emphasize? | [Vertical weighting](HEIGHT85.md) added 43 grapheme edits and lost 12 exact digit sequences across three paired fits on 564 less familiar lines. |
| Can a learned line detector improve handwriting? | [Full-scan checks](HAND74.md) raised complete ordered geometry from 15 to 28 of 33 pages versus v5. Fewer page edits came with 38 fewer exact line readings. |
| Do learned margins help? | [Correcting crop edges](MARGINS79.md) reduced line edits from 282 to 224 and raised complete readings from 24 to 42 of 75 pages. The original detector and readers saw these pages in training. |
| Do the same margins transfer? | On [111 Bongabdo scans](MARGINS88.md), learned edges saved 225 edits and improved 63 pages. One corrected line exceeded the width limit. No complete page was exact. |
| Can margins respect the original width budget? | A [training replay](GUARD97.md) retained support and 53 of 58 saved edits. Padding all final batches to 32 erased the estimated input savings. |
| Did the rule transfer outside fitting? | On [33 excluded scans](GUARD98.md) the width rule retained coverage, gained one match and lost 14 correct conjuncts. Page edits rose from 1,133 to 1,140. |
| Can a change in matching or edit alignment explain the loss? | On [697 unchanged line assignments](PAIRED101.md), the adjusted crops gained 17 conjuncts and lost 31. The net loss remained at least 13 under all shortest alignments. |
| Were the lost conjuncts outside the new crop? | [Holding the source pixels fixed](COMMON102.md), 27 of 31 losses appeared when the transform changed. The comparison cannot separate sampling, placement and edge effects. |
| Can the ensemble alone decode faster? | [Bounded CPU search](ENSEMBLE68.md) matched every result and ran 1.26× faster at the median over 12 four-thread rounds using cached outputs. |
| Can one L40S process more lines? | [Alternating batches between two streams](STREAMS84.md) raised throughput from 856 to 1,000 prepared lines/s at the same precision. GPU reservation rose by 2.11 GiB versus the earlier experiment. |
| Can we limit the host memory needed for those transfers? | [Four reusable slots](RING87.md) reduced pinned staging bytes by 73.47% at 99.60% of paired throughput. All 128 passes matched. GPU reservation was unchanged. |
| How fast are three readers and decoding together? | [Starting the CPU decoder at each ready batch](TRIPLE77.md) lifted throughput from 610 to 858 prepared lines/s with all FP32 values and paths unchanged. |
| Must each worker rebuild the character model? | [Loading frozen terms](PRIOR80.md) took 79.5 ms on one CPU core, down from 1,762 ms. All 702 raw and logical readings matched. |
| Can longer language context select a better line? | [Three trained LSTMs](RERANK82.md) saved three grapheme edits but lost two complete lines and eight correct conjuncts. Only 266 of 564 lines had an exact candidate among 16. |
| Can each reader align a line independently? | [Whole-line scoring](POOL95.md) saved 42 grapheme edits on 564 lines. Its interval crossed zero and it lost five net correct conjuncts. Expanding the list added exact answers on 48 lines, of which it chose one. |
| Does faster probability conversion help? | [Exact mixing](MIXTURE75.md) improved the bounded decoder from 682 to 825 lines/s with four threads. All winning sequences matched. |
| How fast are the neural line predictions? | [GPU graph replay](CRNN70.md) raised one model from 2,192 to 2,642 lines/s before decoding. Every output byte matched. |
| Can a small adapter read handwritten numbers? | [LoRA training and interference](OCR-ADAPTER-TRIALS.md) and [independent Bengali numerals](BANGLALEKHA-NUMERALS.md) report exact script matches and remaining errors. |
| How well do real handwritten pages read? | [Bongabdo page comparison](BONGABDO-PAGES.md) reports two layout methods and two frozen models on 111 scans. The [seven-model comparison](BONGABDO-SEVEN.md) fixes those layouts to measure transfer. [Changing the layout](BONG76.md) cut overall handwriting error from 34.22% to 21.17% with the prior reader, but 62 of 111 pages got worse. |
| Can geometry changes explain handwriting errors? | [Source crops versus automatic pages](BN-DEVELOPMENT-LAYOUT.md) accounts for extra and missed crops. [Batch-order controls](BN-ORDER-CONTROLS.md) isolates reordering and singleton effects. |
| Which comparisons can measure transfer? | [Unused BN pages](BN-UNUSED-PAGES.md) separates two writer folders. [Other numeral forms](BANGLALEKHA-TRANSFER.md) tests 500 additional forms. The [real-document diagnostic](HISTORICAL-LINES.md) separates conflicting historical crops and preserves digit scripts on the workstation. |
| How well do adapters transfer? | [Two-parent comparison](OCR-VERIFIED-TRAINING.md), [visual attention](OCR-VISION-TRAINING.md) and [short printed fields](OCR-FIELD-CONTRAST.md) measure the trade-off between omissions and false readings. |
| Does the v1 vision update help? | [Vision and language training on v1](OCR-V1-VISION.md) trades off composite recognition, prose, printed fields and GPU cost. |
| How do we test a specialist number reader? | [Matched paper conditions](HAND-NUMBERS.md) measure handwritten numeral transfer on 570 forms. [Referral costs](HAND-ROUTING.md) count corrected routing and missed true numbers on 41 separate development sheets. |
| Does resizing help small handwritten numbers? | [Ink-centered resizing and paper-colored padding](HAND-PADDING.md) raised small-field readings from 763 to 1,679 exact out of 1,722. Three readers and their filters still agreed on 17 high-scoring mistakes. |
| Which parts of the updates help? | [Vision and language components](OCR-VISION-ABLATION.md) compares restoring either branch after one joint fit. [Adapter strength](OCR-ADAPTER-STRENGTH.md) reports sensitivity to the scale of the update. |
| Do handwritten field examples help? | [Matched training protocol](OCR-HAND-FIELDS.md) and [BPS field comparisons](BPS-FIELDS.md) separate ink changes from target changes. |
| Are confident readings reliable? | [Token diagnostics](OCR-TOKEN-DIAGNOSTIC.md) and [fitted printed word and line scores](PRINTED-CONFIDENCE.md) track mistakes and coverage separately. |
| Can training overlap input preparation? | [One-batch prefetch](OCR-INPUT-PREFETCH.md) compares run time, memory and tensor identity. [Projection reuse](OCR-PROJECTION-REUSE.md) failed for reshuffled images. The [intact-batch comparison](OCR-PACKED-TRAINING.md) tests a separate training order. |
| Can a model learn word locations directly? | [Reader trained from scratch](PRINTED-SCRATCH.md) measures correct words and positions together. The [independent evidence study](PRINTED-EVIDENCE.md) includes edited pairs and blanks. [Word boundaries](PRINTED-BOUNDARIES.md) tests narrow spacing, weak ink and marked paper. |
| Does mixed-digit practice help? | [Paired training](PRINTED-NUMERALS.md) measures script and digit errors, word splits and regressions on ordinary Latin words. |
| What protects Latin letters? | [Matched retention study](PRINTED-RETENTION.md) compares Latin weighting with preserving the original outputs and measures new alphanumeric errors. |
| Does one letter in training help with several? | [Matched code readers](PRINTED-ALPHA.md) improved paired multi-letter exactness by 29.14 points. Check the regressions on ordinary text and the digit script audit. |
| What changed with Latin font variety? | [Paired typography training](PRINTED-TYPOGRAPHY.md) improved natural mixed codes by 7.47 percentage points, with losses on both Noto families and more high-scoring condensed errors. |
| Can we separate two codes while keeping a wide number intact? | [Digit spacing practice](PRINT-TRACKING.md) reduced joins from 55 to eight of 512 pairs. [Varying ordinary gaps](PRINT-SPACING59-RESULTS.md) improved uneven lines but introduced six new joins. |
| Can local spacing comparisons recover ordinary words? | [Four matched classifiers](SPACING78.md) added 153 correct partitions in the primary comparison and introduced six new joins of previously correct codes. |
| Does choosing every space together help? | [Scoring complete partitions](PARTITION89.md) placed the boundaries correctly on 162 more ordinary lines and completed 865 more page readings. It lost eight previously correct single codes and ten pairs. |
| Is agreement enough to skip manual review? | [Twelve readings at 0.99](REVIEW81.md) still passed 53 numeric errors on 27 bands. They delivered only 449 of 4,096 pages correctly without review. |
| Can a model locate missing numbers for review? | [Numeric position estimates](SUPPORT91.md) reduced unflagged errors from 35 to 15 at the same 1,075 referrals. Correct pages without review fell from 1,753 to 1,657. |
| Does JPEG affect OCR on known amounts? | [Matched printed amounts](CAPTURES83.md) fell from 97.61% exact to 95.17% at quality 78 and 85.75% at 48. At quality 78 three readers agreed at 0.99 on 60 wrong amounts. |
| Can punctuation practice protect amounts? | [Twelve controlled fits](AMOUNTS86.md) raised paired clean and JPEG success from 4,159 to 4,321 of 4,608. Bare decimals lost 48 net successes, and three fits still agreed on one wrong amount at 0.99. |
| When is one region safe? | [Reader’s field trial](READER-FIELDS.md) recovers split numbers in known one-value rectangles and fails every two-code control. |
| Can we preserve spacing and numbers? | [Five boundary methods](PRINTED-LINE-CONTEXT.md), [line confidence](SPACING-CONFIDENCE.md) and the [mixed-number comparison](PRINTED-NUMERALS.md) measure complementary errors. The [line pipeline](../finetune/printed_words/LINE-PIPELINE.md) checks throughput and numerical agreement. |
| Do unfamiliar page layouts break printed reading? | On [48 invented pages in four new layouts](PAGES104.md), every line was found and 99.58% of words were exact in position from the original, 99.52% from a JPEG copy. All numeric words were exact. Only 41 and 40 pages were complete. |
| Do harder numbers break those layouts? | With [script switches and lettered codes on the same pages](PAGES105.md), 355 of 408 numeric words were exact and 36 of 48 pages carried a silent numeric error. Controls and ordinary words were unchanged. Every switched-token error exchanged lookalike digits across scripts. |
| Can a rule on the text refer those numbers? | On a [new panel](PAGES106.md) a narrow rule referred 26 of 48 wrong numeric words and 21 correct ones. 20 of 48 pages still carried a silent numeric error, because 18 wrong readings look like an ordinary number. |
| Which capture faults hurt printed pages? | [Six captures of the same pages](PAGES107.md) show compression, weak contrast and noise cost at most three words. A 1.2-pixel blur cut exact words from 99.58% to 88.51% and put a silent numeric error on 35 of 48 pages. |
| How much blur can the printed reader take? | [Six blur strengths](PAGES108.md) show a knee between 0.8 and 1.0 pixel. Numbers fail first and silently: at 1.0 pixel 27 of 48 pages had a changed number while 96.19% of words were exact. |
| Can a sharpness measure refer blurred pages? | A [measure fixed in advance](PAGES109.md) referred every page at 1.1 and 1.3 pixels of blur and no sharp, noisy or compressed page. At the 0.9-pixel knee it caught three of 15 pages with a numeric error, because it tracks stroke weight more than damage. |
| Can a blur measure that ignores stroke weight do better? | A [second measure](PAGES110.md) with a threshold between the 0.7 and 0.8-pixel development pages referred all 56 pages with a numeric error and no sharp page. It also referred 146 pages without one, because the damage follows the typeface and a blur measure cannot see that. |
| Does training on blurred lines move the blur knee? | [Six fits, three of them on half-blurred lines](BLUR111.md), show pages with a numeric error under blur falling from 52, 22 and 52 to 9, 2 and 3 of 144. The recipe still failed its sharp-page and development lines, largely through one unstable word form, so the frozen reader stays. |
| Is PaddleOCR v1 worth word evidence for printed pages? | [One lab-only read of the same crops](V1LINES112.md) says no. It read 95.23% of sharp words and 82.52% of sharp numbers, and often wrote Bengali-digit numbers in ASCII digits. Its text was steadier under blur than the scratch reader's. |
| Does blur training cost words on sharp pages? | On [a sharp panel with 1,174 word forms and six seeds](SHARP113.md) the blur fits lost 67 of 54,846 ordinary words and no numbers, and the gain under blur repeated in every seed. What remains is a small rise in letter-case errors. |
| Do the blur fits read real scans no worse than their controls? | On [693 scored pages of real scanned Bangla books](REAL114.md), read once by all thirteen models, the blur fits read 30,918 fewer words, 819 fewer numbers and 127,102 fewer matched characters than their controls over six seeds. The line fixed in advance was not met; the frozen reader stays. |
| Does the Reader's page preparation work on real scans? | On [all 1,159 pages of both splits](PREP115.md) the pinned Reader prepared 56.2% without error; only 13.9% yielded bands usable under the fixed definition, 410 pages collapsed a band over 256 pixels and 98 produced none. The scan-service segmenter matches the transcript within 1 line on 50.3% of pages. |
| Do more same-shape capitals in training remove the blur fits' case errors? | On [a new panel carrying the same-shape capitals and small letters](C116.md), the three augmented blur fits made 135 case-only errors against their controls' 13 and lost 170 of 27,477 sharp ordinary words. The blur gain held, but two of the three fixed lines were not met, so the augmentation is not kept and the frozen reader stays. |
| Does the wide blur rule refer the real-scan pages that carry a numeric error? | On [Real 114's 693 scored real-scan pages](W117.md), the unchanged Pages 110 `wide` rule referred 42 of the 653 pages carrying a numeric error — 6.4%, against the nine in ten fixed — and none of the 40 pages without one. Real scans are sharp to the measure (median steepness 996 against the 565 threshold), so most real-scan numeric errors are not blur damage. The rule is precise but its recall is 6.4%; the threshold does not transfer and the frozen reader stays. |
| How well do complete receipts read? | [Reader preparation and placement](READER-RECEIPT-PAGES.md) tests 96 pages with known rotations. The [content exercise](READER-LINE-CONTENT.md) separates structural acceptance from correctness. [Image format replay](READER-FORMATS.md) compares the same notices in PNG, JPEG, TIFF and PDF. |
| Do the two pilot scorers agree? | [Scripted Gateway and Reader responses](READER-PILOT90.md) exposed six lossy projections and three silent numeric disagreements in 36 cases. Caller flags and rejected pages need separate evidence. |
| Can eight receipt lines fit in one page budget? | [Reader and Gateway replay](READER-BUDGET103.md) passed preflight on 96/96 receipts at ten calls and 0/96 at three for each caller. The separate response check kept all 768 lines and both reviews unchanged. Usage was simulated. |
| Which receipt values reached extraction? | [Reader field replay](READER-FIELDS92.md) preserved 219 correct observations, withheld 33 present values and added 31 optional issues on correct totals. No wrong observed amount was available to test detection. |
| Does checking the amount verify its role? | [Swapping both label channels](READER-ROLE99.md) attached all 24 distinct amounts to the opposite role despite numeric agreement. Fixed bounds withheld them and preserved all 48 clean controls. |
| Did a second shape reader catch wrong amounts? | [Reader's glyph comparison](READER-AMOUNT94.md) returned nine tokens from 3,072 amounts and none on JPEG. OCR already had all nine right. |
| Can two learned readers check more amounts? | [Two small networks](VERIFY96.md) correctly confirmed 8,556 of 9,216 readings, up from 15 with shape matching. Both offered numbers for five alphanumeric code images. |
| Can a single letter prevent a numeric suggestion? | [The letter detector](LETTER100.md) reduced false offers on one-letter codes from 200 to 36 and suppressed seven correct numbers. All six OCR readers agreed at 0.99 or higher on six surviving false offers. |
| Which acceleration preserves answers? | [Packed vision and graph decoding](OCR-VARLEN.md) and [greedy token polling](OCR-GREEDY.md) test handwriting and print under reversed timing sweeps. |
| What can overlap GPU reading? | [One-batch CPU preparation](OCR-LOOKAHEAD.md) improved throughput 8.20% on handwriting and 5.30% on print without changing the input tensors or output IDs. |
| How fast is printed OCR? | [Batch and CUDA graph trials](OCR-GPU-TRIALS.md) report output changes, memory and latency alongside throughput. |
| Does batching change handwriting? | [Handwriting scheduling](BN-GPU-SCHEDULING.md) compares CUDA graphs and geometry sorting, measuring changed answers separately. |
| Can vision attention avoid repeated device synchronization? | [Vision offsets](OCR-VISION-OFFSETS.md) checks exact intermediate features, predictions and paired timing. |
| Do page crops retain meaning? | [Reader holdout, layout diagnostics and concurrent load](OCR-LAYOUT-AND-LOAD.md) compare full pages with ordered lines and verify cell identity. |
| Can the models locate the text themselves? | [Native spotting](OCR-SPOTTING.md) separates missing regions from incorrect readings. [v3 and v5 on the same pages](OCR-SPOTTING-LAYOUT.md) checks merged grid cells. The [small-grid experiment](OCR-SMALL-GRID.md) reports exact cell assignments and when the detector deferred. [Recognition on the same tables](OCR-GRID-RECOGNITION.md) checks labels, order, word placement and complete tables. |
| How well do tilted small tables work? | [Closed-cell layouts](GRID62.md) located all 1,184 cells, yet only 44 of 128 tables were fully correct. Every failed table had a mixed-digit error. |
| Can mixed-digit training fix table readings? | [Matched table readers](GRID69.md) raised complete views from 130 to 356 of 384 across three seeds. All remaining numeric failures split numbers into two fragments. |
| Is Gemma reliable for extraction? | [Matched Gemma trials](GEMMA-GPU-20261217.md) separate strict JSON, source spans, absent fields, Bangla wording and GPU load. [Paired receipts](RECEIPT-PAGES.md) and [field extraction](RECEIPT-CHAIN.md) separate reading errors from mistakes on clean text. |
| Can a citation prove the role? | [Controlled receipt pairs](GEMMA-ROLES.md) show where explicit role instructions improved both models, and where a real quote still gave the wrong answer. |
| Can a model select the right line and abstain on ambiguity? | [Four versions of each receipt](GEMMA-LINE-ROLES.md) gave 46 of 60 complete groups for the deterministic parser, 29 for Google and one for Comptech with detailed instructions. The report separates JSON failures from mistaken selections. |
| Does a JSON schema fix wrong-role claims? | [Constrained Gemma](GEMMA-GUARD.md) made all Comptech answers parse, exposing 117 new unsupported choices under the detailed instruction. |
| Does Claude help on the same invented text? | [Ordinary replies](CLAUDE-ORDINARY.md) failed mainly on format and token limits. [Native JSON](CLAUDE-SCHEMA.md) improved Sonnet from 25 to 96 exact pages of 120. It still made 14 false claims. |
| Do learned selectors transfer to new receipt wording? | [Cross-author study](ROLE71.md) passed 13/96 groups for the small ensemble and 3/96 for the rules. Google led at 22. All three made unsupported assertions. |
| Can a reader learn canceled claims separately? | On [512 receipts](ROLE93.md), separate role and status supervision scored 902 of 1,536 decisions, direct training 908 and rules 1,070. Separate improved totals but hurt IDs. |
| What was loaded? | [Snapshot evidence](SNAPSHOT-EVIDENCE.md) verifies all 62 files and records remaining package issues. |
| Can Reader call the models? | [Gateway drill](reader-gateway.md) reproduces request rejection, attribution, request budgets, outages and scripted rollback. The [opt-in synthetic route](READER-BODY-PROBE.md) accepts matched inputs but still lacks model evidence. The [response inventory](../docs/READER-NATIVE-SHAPES.md) preserves structure without values. |

## Historical evaluations

Use the audit above when interpreting older page-split and training
claims. Different preprocessing, normalizations and sampling rules can
change these scores.

| File | What it covers |
|---|---|
| [PRINTED-BAKEOFF-RESULTS.md](PRINTED-BAKEOFF-RESULTS.md) | Printed juktakkhor bake-off: Tesseract, EasyOCR, PaddleOCR-VL-1.6-Bangla, Qwen3-VL |
| [HANDWRITING-RESULTS.md](HANDWRITING-RESULTS.md) | Handwritten juktakkhor bake-off on held-out BN-HTRd pages |
| [FINETUNE-V1-RESULTS.md](FINETUNE-V1-RESULTS.md) | Handwriting fine-tune v1 (published as zeshaq/comptech-paddleocr-bangla 1.0) |
| [FINETUNE-V2-RESULTS.md](FINETUNE-V2-RESULTS.md) | Fine-tune candidates v2, v2b, v2c (none beat v1 on real documents) |
| [SCAN-SERVICE-RESULTS.md](SCAN-SERVICE-RESULTS.md) | Page-level scan service results, segmenter v3 vs v5 |
| [LLM-BAKEOFF-RESULTS.md](LLM-BAKEOFF-RESULTS.md) | Bangla LLM bake-off |
| [GEMMA-FINETUNE-RESULTS.md](GEMMA-FINETUNE-RESULTS.md) | Gemma 4 31B Bangladeshi Bangla fine-tune (zeshaq/comptech-gemma-bangla) |
