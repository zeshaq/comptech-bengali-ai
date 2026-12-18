# Model development and release queue

The Bengali AI repository owns training recipes, model evaluation and versioned model releases. Document Reader owns document preparation, geometry, response checks and caller integration. Comptech AI Gateway owns authenticated model access, limits and trace records.

The [Bengali AI roadmap](ROADMAP.md) connects the research queue to Reader milestones and release decisions. The [pilot acceptance proposal](ACCEPTANCE.md) distinguishes completed studies from evidence needed for a trial.

## Decision on 18 December 2026

Keep the published releases and current application routes unchanged.
The [offline results](../results/README.md) cover the model comparisons
and integration checks below. These experiments used GPU-0 for Gemma and GPU-1 for OCR after
checking availability. This allocation was temporary. Recheck each
device before any new work.

* Use the printed base on ordered line crops as the offline printed
  comparison, and v1 as the historical handwriting control. Retain the
  original digit script. Discard the process to undo a LoRA merge.
  Keep the ordinary cache and batch one as the decoding reference.
  The [seven-model page comparison](../results/BONGABDO-SEVEN.md)
  found no improvement over stock v1 on the fixed 111-page layouts.
* Keep the scratch reader offline. Check the [page results](../results/READER-RECEIPT-PAGES.md)
  and [table recognition](../results/OCR-GRID-RECOGNITION.md) before
  interpreting individual word scores. Eight wrong numbers in the
  [format comparison](../results/READER-FORMATS.md) passed 0.99 on
  both line and word scores. Refit and verify confidence on
  disjoint samples after any change to foreground, cuts or recognition.
  Suppressing cuts in [one known value](../results/READER-FIELDS.md)
  merged every two-code control. Keep ordinary cuts on lines.
  Never infer field completeness from agreement on fragments.
  [Digit spacing practice](../results/PRINT-TRACKING.md) reduced
  adjacent-code joins. [Varying ordinary word gaps](../results/PRINT-SPACING59-RESULTS.md)
  introduced six new joins on previously correct pairs. Measure both
  missed and extra boundaries by spacing and keep a compact control.
  [Comparing gaps locally](../results/SPACING78.md) improved partitions
  and still produced six new joins on a separate panel. [Scoring
  complete partitions](../results/PARTITION89.md) reduced extra
  cuts by 242 and added ten missed spaces. Five previously correct
  code pairs merged under every reader. Keep Varied as the control
  and test for losses on individual codes. [Unanimous
  agreement at 0.99](../results/REVIEW81.md) missed 34 failed fields
  and 19 extra claims. Keep numeric verification independent of these
  scores and count the cost of referring a whole page.
  [Predicting the positions of numbers](../results/SUPPORT91.md)
  reduced unflagged errors at a fixed budget. It cost 12 correctly
  read words and 96 complete automatic pages. Keep this ranking offline.
  Preserve source pixels when possible. [One JPEG pass at quality 78](../results/CAPTURES83.md)
  cost 169 net exact amount readings out of 6,912. Punctuation alone
  explained 293 of 334 errors on the compressed inputs.
  [Training on amount marks](../results/AMOUNTS86.md) helped grouped
  amounts but hurt simple decimals, digit strings and both word controls.
  Preserve plain-number and code controls during compression practice.
  Even three high scores agreed on a wrong value after fine-tuning.
  [Two new number readers](../results/VERIFY96.md) confirmed
  8,556 correct amounts in 9,216 attempts and supplied a correct
  alternative for 264 errors. The networks agreed on five out-of-scope
  code images. Retain the original evidence and keep this check offline.
  The [single-letter check](../results/LETTER100.md) still allowed
  36 false offers on one-letter codes and two on two-letter codes,
  and withheld seven correct numbers. Six OCR readers supported six
  of those incorrect offers at scores of at least 0.99. Do not infer
  field type from agreement. Preserve the caller's field definition,
  source location and original reading for review.
  [Practicing alphanumeric codes](../results/PRINTED-ALPHA.md) improved
  multi-letter fields but lost three correct ordinary digit sequences
  per fit. Keep the original reader and the numeric controls.
* For ordered offline inference sweeps, [prepare one batch ahead](../results/OCR-LOOKAHEAD.md)
  with the measured decoder settings. Keep serialized preparation for
  the control. Verify input tensor and output token parity for new workloads.
* For repeated training use an identical numerical control. [Strict input
  prefetch](../results/OCR-INPUT-PREFETCH.md) reproduced both learned
  tensors and all development answers. [Projection reuse](../results/OCR-PACKED-TRAINING.md)
  requires an audited schedule with unchanged batches and frozen vision.
  Ordinary reshuffling failed the feature check. Changing batch order
  can also alter [handwriting inference](../results/BN-ORDER-CONTROLS.md).
* Keep the [digit-only reader](../results/HAND-NUMBERS.md) off general
  inputs. It can confidently turn unrelated letters into Bengali digits.
  Its transfer check uses prelocated synthetic fields composed from real
  handwriting. [Centering on detected ink](../results/HAND-PADDING.md)
  helped small fields, but three readers and their filters still agreed
  at high scores on 17 wrong answers. Preserve the unmodified inputs.
  For [original line model tests](../finetune/hand_lines/PILOT.md)
  use the reserved training-internal folders and label-overlap analysis.
  Keep [logical character order](../results/HAND-LINES.md) for the
  [decoder and CPU replay](../results/HAND-BEAM.md).
  The [training variation study](../results/HAND-VARIATION.md) did
  not establish a clear primary gain. Use the same decoding methods
  when benchmarking [full handwritten pages](../results/HAND67.md).
  Keep the archived and repeated controls separate.
  For repeated private decoding on the workstation, [load the fixed
  character weights](../results/PRIOR80.md) after verifying both table
  and bound digests. The weights remain private. Keep the original builder.
  For repeated three-reader sweeps on the same L40S workload, [start
  CPU decoding](../results/TRIPLE77.md) at each completed transfer,
  consume the batches in order and verify all logits and paths. Keep
  the initial device barrier as a control. [Use two alternating
  streams](../results/STREAMS84.md) for this fixed queue when memory
  allows. Keep inputs and graph outputs separate on each stream.
  The two-stream process reserved 4,408 MiB. Retain a one-stream
  fallback and recheck other schedules.
  [Reuse four pairs of pinned buffers](../results/RING87.md) for
  this queue. Wait for transfer, hashing and decoding before reusing
  a slot. This cut pinned host capacity by 73.47% while retaining
  99.60% of paired throughput. GPU reservation stayed at 4,408 MiB.
  [Reranking the same 16 options](../results/RERANK82.md) with a
  recurrent character model did not improve the primary comparison.
  On 298 of 564 lines no candidate was exactly correct. Measure search
  coverage and selection errors separately. [Whole-line scoring](../results/POOL95.md)
  saved 42 edits with uncertain gains and lost five correct conjuncts.
  Retain the original decoder and reader. [Learned vertical
  weighting](../results/HEIGHT85.md) added 43 edits and lost 12 exact
  digit sequences across the three paired fits. Even the disabled gate
  changed training relative to the archive. Keep matched controls.
  The [learned detector](../results/HAND74.md) recovered missed lines
  but introduced errors where both layouts found the same lines.
  Keep v3, v5 and known-box controls and evaluate changed boundaries
  separately from line recovery. Landscape performance remains weak.
  [Learned crop margins](../results/MARGINS79.md) improved recognition
  with unchanged match sets inside the detector training corpus. Keep
  the detector and all three edge models frozen for separate transfer
  comparisons. On [111 other scans](../results/MARGINS88.md) the learned
  edges saved 225 edits and lost one reading to the width limit. Check
  support before replacing any rectangle. [Keeping the original width
  class or smaller](../results/GUARD97.md) passed the internal training
  replay. It cost four correct lines compared with unrestricted corrections.
  On [33 scans excluded from fitting](../results/GUARD98.md)
  the same width check added seven page edits and lost 14 correct
  conjuncts. The [same 697 matched detections](../results/PAIRED101.md)
  lost at least 13 net conjuncts with the prior under every optimal
  edit alignment. All 31 individual losses occurred within the
  unchanged padded width class. In a [shared-pixel comparison](../results/COMMON102.md)
  27 losses appeared only when the transform changed. Each retained
  both padded width and batch size. Keep the original boxes, test
  placement and sampling separately, and verify parity after any
  batch change.
  On the [Bongabdo layout comparison](../results/BONG76.md), most
  savings came from pages with more crops. The same reader made
  703 extra grapheme errors where counts stayed equal. Do not choose
  a layout by crop count or reuse this corpus for development.
* Before training, check the [source inventory](HANDWRITING-DATA.md),
  [BPS sheet exclusions](../results/BPS-GLYPH-AUDIT.md) and
  [BN-HTRd audit](../results/BN-CROP-AUDIT.md).
  The old archive contains shifted line crops, including pixels from a
  reserved word-evaluation page. New experiments must identify the
  parent and source manifests. Track any inheritance from v1 separately.
* Compare [Gemma](../results/GEMMA-GPU-20261217.md) on source values and
  absent fields before considering wording. Strict JSON and a unique
  source span can still put a true date in the wrong field. Neither
  receipt checker is a production acceptance rule. The
  [paired role comparison](../results/GEMMA-ROLES.md) distinguishes an
  extra punctuation mark from selection of a competing literal.
  The [line selection study](../results/GEMMA-LINE-ROLES.md) found
  false claims even when every unique answer was present inside
  Comptech's responses. Keep strict parsing and count absent fields,
  repeated evidence, conflicts and supported fields separately.
  The [independent wording comparison](../results/ROLE71.md) found
  that learned labels reduced claims on absent fields but increased
  them on conflicting and duplicate fields. Count newly introduced
  errors alongside removals. Do not use selection agreement or strict
  schema validity as sufficient evidence for automatic extraction.
  [Separate role and status training](../results/ROLE93.md) removed
  120 unsupported claims and introduced 106. It also lost 20 net
  supported selections. Keep the rule-based comparison and measure
  switches between two wrong lines even when their text matches.
* Keep [closed cell boundaries](../results/GRID62.md) and repeated
  readings separate. [Mixed-digit training](../results/GRID69.md)
  reduced errors, but two copies still agreed on a truncated prefix.
  Keep every extra region and test complete values.
* The [typography experiment](../results/PRINTED-TYPOGRAPHY.md) is
  limited to known fields. Keep the earlier control for ordinary text
  and count wrong digits and compact-code failures on new sources.
* [Structured Gemma](../results/GEMMA-GUARD.md) made unsupported
  claims in valid JSON. The standalone [ordinary](../results/CLAUDE-ORDINARY.md)
  and [schema](../results/CLAUDE-SCHEMA.md) comparisons used authored
  text only. Keep their responses out of model training. These trials
  are closed. They confer no Gateway eligibility or fallback authority.

## Gateway eligibility

The [offline contract drill](../results/reader-gateway.md) used Gateway
`bd35eb84c6`. Its private model policy requires owner approval of the
exact weights and lock and permits Apache 2.0 or MIT. See Gateway's
`docs/comptech/plan-document-reader.md` at `f97f66f533` for its separate
synthetic trial. A [follow-up with Reader](../results/READER-BODY-PROBE.md)
at `614b730` checked both example callers. The dedicated parser can accept
the six pages and 28 crops for each caller under explicit fixture grants.
It requires the synthetic model name, valid identities and trace fields.
A page approval does not cover a line image. The example counters stop
every tested page at the fourth line request. A later
[signed synthetic drill](../results/READER-BODY-PROBE.md#signed-synthetic-follow-up)
at Reader `6471416` passed 12 checks each on both Gateway revisions,
including `b4fc4563b1`. Reader can reject an impossible page budget
before sending the first crop. The default configuration
enables no Reader policy. No direct application-to-model path, hosted
fallback or grant was added.

In a separate [offline parser replay](../results/READER-BUDGET103.md)
using the scratch reader's archived observations, both callers
preserved 768 positioned lines and 96 complete review records each.
All 96 eight-line receipts fit the test budget of ten calls per
minute with empty windows. None fit the three-call example. Round
each request's byte estimate up separately before adding its answer
allowance. The largest receipt reserved 45,484 tokens. The version
echo, envelope and usage were simulated. Keep the approved fixture
roster and live limits unchanged.

The [offline response and scoring exercise](../results/READER-PILOT90.md)
used Reader `704f612` with Gateway `fd8ddc6abb`. Preserve the original
line transcript, word boxes, raw warning areas, stage of rejection
and verified usage. Six of 36 cases could not be carried into the
word ledger losslessly. The scorers also disagreed on three silent
numeric outcomes. Align number and sign handling with Reader and
both callers before combining pilot totals.

The [receipt field replay](../results/READER-FIELDS92.md) reproduced
every archived word and line score in the extracted evidence. Reader
withheld four invalid amounts and 29 ambiguous dates. The optional
amount check added issues to 31 correct totals. No erroneous value
reached observed status in this small replay. In a separate
[field comparison](../results/READER-AMOUNT94.md) Reader's shape
function returned nine readings on 3,072 amounts. It returned none
on any of the 306 Marks mistakes across three fits. Treat withheld
answers separately from verified agreements and disagreements.
In a [two-row scripted replay](../results/READER-ROLE99.md), numeric
comparison agreed with all 24 distinct amounts attached to the wrong
role when both text channels swapped labels. Preserve the anchor,
line transcript, value occurrence and form revision. Use caller-supplied
regions only when the layout is known. Count withheld fields separately.

| Snapshot | Evidence and action |
| --- | --- |
| [Printed base](https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/tree/1429249a4aff1455812af052e58701cf2462684c) and [v1](https://huggingface.co/zeshaq/comptech-paddleocr-bangla/tree/89dff80b34cb7c70e914d75deb67d3ab414a3c02) | Both ship CC BY-SA 4.0 plus an upstream Apache notice. Keep both and all derivatives offline under this Gateway policy. Preserve the attribution and change history and review the [share-alike terms](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en) before sharing an adaptation. |
| [Comptech Gemma](https://huggingface.co/zeshaq/comptech-gemma-bangla/tree/85e877da0194d48041fcdf91292fa55c21cb1b30) | Its card declares Apache 2.0. The pinned LICENSE omits two words in [section 4(d)](https://www.apache.org/licenses/LICENSE-2.0). Gateway's licence matcher rejected it. Obtain a reviewed publisher revision, preserve NOTICE and recheck file eligibility. |
| [Google Gemma](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) | Its card declares Apache 2.0. The staged snapshot lacks a separate LICENSE. No exception or vision use was approved. Both Gemma runs were text only. |

Two independent checks reproduced the licence mismatch. The Comptech
file SHA-256 is `157791a5ab9ba85fea23c980bd85269a69bd6a28464c1c79a51dfcc37fb92784`.
Gateway's reference file hashes to
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.
The pinned model omits “text” after NOTICE and “attribution” before
notices. These are observations about the lock checker. Retain the
original files without rewriting them. The [full snapshot check](../results/SNAPSHOT-EVIDENCE.md) found
13 filenames outside the allowlist, including `processor_config.json`
in all four lab snapshots.

Before any future trial, deliver the exact repository revision, per-file
SHA-256 and sizes, processor and template digests, licence and notices,
image and lock digests, served identity and revision, selected GPU UUID,
memory headroom, limits and rollback target to Gateway. Use the
[response inventory](READER-NATIVE-SHAPES.md) to document native
model-list, chat and usage field types, nesting and nullable fields
without payload values or dynamic keys. Extra fields can prevent readiness or completion
even when null. Keep repository
code disabled. Verify the approved model offline with an invented page,
native JSON, real word and line coordinates and scores, the echoed
crop version, bounded token usage, and paired records for each identity.
Reader must reject incomplete evidence. The [native line prompt](../results/OCR-SPOTTING.md)
emits raw text and line corners without the required scored word positions.
A text-only replay or a successful
scripted control cannot satisfy this requirement.

## Parallel changes

Give each active development session a separate Git worktree and branch. Before editing, check the active branch, local changes and upstream changes. Use explicit commit hashes in comparisons. Keep training data, model weights, credentials and generated user content outside Git. Review one candidate change at a time before merging. A running training job must keep its own immutable settings and output directory.

## Next comparisons

1. Start from the published handwriting v1 checkpoint. Keep v2 variants experimental pending a new comparison on difficult handwriting and hallucinations. Include the printed base model for printed text.
2. Benchmark v3 and v5 separately on paragraphs, tables, scribbles and dark edges. Report missed and duplicated crops alongside character and grapheme errors. Include a grid with both merged cells and repeated values. A cell count must be checked against distinct source regions.
3. Test Gemma's Bangladeshi wording separately from factual extraction. Compare the base model and fine-tune on identical prompts. Require extracted values to point to a source span. Keep original readings alongside proposed corrections.
4. Record repository and model revisions, licence review, evaluation split, scorer version, generation settings, time, throughput, peak GPU memory, failure counts and the rollback target. Keep final evaluation examples out of training and prompt selection.

## Two-server commissioning

Follow [the local setup guide](LOCAL-SETUP.md) after confirming the actual hardware. Use a read-only inventory first. Check driver and GPU model, count, free memory, active jobs, topology, CPU, system RAM, disk space and internal connectivity. Assign GPUs by device identity after checking existing reservations. Keep separate directories per model revision and per experiment.

If both machines have two available L40S cards, start with printed and handwriting OCR on separate devices on the first machine. Test Gemma inference on one device on the second machine, leaving the other available for evaluation. Measure memory headroom before increasing context or concurrency. Schedule training separately from serving. Bind model endpoints privately and validate gateway-only access before product traffic.

Prove readiness with an invented page, gateway attribution, error handling and a rollback exercise. Test each service independently and under concurrent load. Keep existing model routes until the candidate passes the agreed release tests.
