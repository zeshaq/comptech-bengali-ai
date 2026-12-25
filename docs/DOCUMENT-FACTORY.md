# Bengali Document Factory

**Planning baseline · 26 December 2026.** The first deliverable is a
count of pages that can supply trustworthy Bengali text, with separate
counts for pages that need transcription, rights review or exclusion.
Use the [work package](WORK-PLAN.md#phase-5-preparation) for the first
session. The pipeline, services and experiments below are proposals.

```mermaid
flowchart TD
    A[Local inventory or cleared acquisition] --> B[Check rights and prior use]
    B -->|Unresolved or reserved| C[Exclude and record reason]
    B -->|Cleared| D[Group duplicates and assign split]
    D --> E[Verify rendered text and geometry]
    E -->|Missing references| F[Human annotation and review]
    F --> G[Verified references]
    E -->|Verified| G
    G -->|Training sources| H[Clean and simulated scans]
    H --> I[Matched training runs]
    G -->|Separate real development sources| J[Compare readers and routing]
    I --> J
    J --> K[Independent review and decision]
```

## What we already have

The read-only inventory counted 243,404 files (26.77 GiB) across the
collection, including archives, extracted copies and auxiliary files.
The PDF metadata pass counted pages before deduplication. It found
18 groups of byte-identical PDFs with 21 extra copies. That leaves
2,165 distinct PDF byte streams. Unique page count, text quality and
training eligibility are still unknown.

| PDF group | Files | Pages | First disposition |
| --- | ---: | ---: | --- |
| Handwriting downloads | 2,013 | 48,359 | Check rights and actual content type before classifying as handwriting |
| Printed book downloads | 85 | 39,152 | Check editions, rights and overlap with evaluation books |
| Top-level PDFs | 19 | 540 | Establish provenance and sensitivity |
| Bangladesh Gazette 2026 | 67 | 423 | Private testing only under the local source note |
| Personal printed scans | 2 | 20 | Private pending review and confirmation of any matching originals |
| **Total** | **2,186** | **88,494** | **File metadata only** |

The ten named datasets include four document collections below and
six in the [handwriting inventory](HANDWRITING-DATA.md). The Gazette
PDFs appear in both inventories and count once. Source notes provide
starting information for review. Verify the specific materials and
allowed uses before copying, training or sharing.

| Collection | Local evidence | Action |
| --- | --- | --- |
| [Bangla Text Detection and Recognition](https://doi.org/10.17632/n57phs3k4t.1) | 2,332 JPEGs and 1,166 DOCX files. Seven transcripts were empty in Real 114. | Evaluation only. Preserve all related images with their book. The six development books cover 137 usable pages and the 39 test books cover 1,022. Keep test books closed. [Split protocol](../results/REAL114-PROTOCOL.md) |
| [BengaliPrintDB](https://doi.org/10.17632/5d9dtxkpmw.1) | 450 scans from nine books without transcripts. | Check book overlap and rights. Obtain independently checked references before scoring. [Source register](../README.md#datasets-and-licences) |
| [BanglaFinDoc](https://doi.org/10.17632/8vdh8pktj4.1) | 339 images, 334 records and 2,001 labelled rectangles. Numeric filename matching yielded matching dimensions for only 5 records. | Quarantine the mapping. Recover the publisher's correspondence, verify dimensions and visually overlay regions. Even matching dimensions cannot prove identity. Obtain text references separately. |
| Bangladesh Gazette 2026 | Official notices with no open licence recorded. | Keep the private evaluation restriction. Confirm any additional use separately. |

Preserve existing controls for BPS2025, BanglaLekha-Isolated and
Bongabdo. Keep BanglaWriting's noncommercial restriction, PromitoLipi's
unresolved class mapping and Dolil's sensitive records visible in the
catalogue. BN-HTRd is tracked separately. Use the prior study ledgers
to exclude reserved sources before any content inspection.

## DATA-01 receipt · 26 December 2026

The [catalogue command](../scripts/document_catalogue.py) reproduced
all five group totals above. Independent reaggregation of the private
ledger verified both file hashes, 2,186 opaque PDF IDs, 2,165 distinct
hashes, 18 duplicate groups and 88,494 pages. The source register covers
all ten collections at collection level. The PDF ledger records 2,119
pending rights or prior-use checks and 67 Gazette files for private review.
No page has yet been cleared for training by this audit.

The initial metadata run used no PDF reservation list. Known protected
book and handwriting sources are image collections excluded from page
inspection. The counts cannot establish whether downloads reproduce
reserved works. Before DATA-02, reconcile editions and reservations
against the private study ledgers and admit only explicitly cleared sources.

For repeat inventories, use a fresh private destination outside Git and
the input tree. Supply one lowercase SHA-256 per reserved PDF. A matching
copy gets no page inspection. Use `--no-reserved-pdfs` only after confirming
there are no PDF reservations. Retain the receipt and both ledgers together.

```bash
python3 -B scripts/document_catalogue.py "$DATA" "$PRIVATE/data01-new" --reserved "$PRIVATE/reserved-pdfs.txt"
```

## DATA-02 private Gazette audit

Only the Gazette had an identified private testing use. The other
2,119 PDFs (88,071 pages before deduplication) remain pending rights
and prior-use checks. The 67 Gazette files had unique hashes across
the full catalogue. Earlier lab work selected 19 pages. Excluding
all 13 documents named in either saved selection or its scoring key
removed 37 pages. Previous selection work considered the wider corpus,
so the remainder is development material.

| Private inspection | Documents | Pages |
| --- | ---: | ---: |
| Prior selection excluded at document level | 13 | 37 |
| Inspected with Poppler | 54 | 386 |
| Total | 67 | 423 |

Of the 386 inspected pages, 332 had extracted text without a listed
raster image and 54 had both. None were image-only, blank, vector-only
or unreadable under the classifier. Only six contained any character
in the Bengali Unicode block. This measures raw extraction before any
legacy-font conversion. A page can contain English or encoded Bengali
even when that count is zero.

For each combination of layer type and Bengali character presence,
compare the top of the first page in ledger order against its extracted
opening. All four samples had visible mismatches across mastheads,
body text and a table. This diagnostic cannot estimate the corpus error
rate. Zero page transcripts and zero geometries were independently
verified for training. Legacy font decoding and human verification
remain open needs.

The [classifier](../scripts/pdf_layers.py) takes the private DATA-01
directory, Gazette PDF directory, reviewed SHA-256 allowlist and a fresh
private destination, in that order. Construct the list by excluding the
previously selected documents and any newly reserved sources. The
operator owns that exclusion step. The command hashes files for identity
and invokes Poppler only for listed unique Gazette entries marked for
review. The initial receipt was independently checked against the exact
allowlist, exclusions, per-document totals, inventory and page ledger.
The synthetic controls include raster text with a contradictory invisible
text layer. Both text and geometry require separate validation.

## DATA-03 financial annotation audit

The prior private crop preparation script suggested sorting the full
set of 339 original upload names lexicographically, including the five
without annotations. Use the one-based rank to index the zero-padded
image sequence. Across 334 records with 2,001 rectangles, direct numeric
matching reproduced dimensions for five records. Ranking reproduced
dimensions for all 334. This remains a hypothesis about the export order.

Quarantine 243 records with shared dimensions and 47 more linked to
prior field work. The private ledger identifies 171 prior-use records
by matching current file hashes for the original filenames, including
copies. Thirteen records correspond to images with duplicate bytes.
One rectangle failed geometry checks. These flags overlap. The result
is 290 quarantined records and 44 candidates for private review. Five
images remain unassigned. Zero mappings are verified.

The [audit command](../scripts/findoc_mapping.py) requires the collection
root, a fresh private destination and `--prior` with the private field
ledger. Keep any `--review-ids` file and generated HTML private. The
overlay uses local image links. Only synthetic overlay fixtures have
been checked. Keep #30 open pending approved visual review and
independent source confirmation. Do not use these candidates as labels.

## From documents to verified examples

1. **Register sources.** Start with the existing inventory. Assign opaque
   source, document, page and parent IDs. Store acquisition date, version,
   origin, attribution, permitted uses, sensitivity, content hash, prior
   studies, reviewer, split and exclusion reason privately. Default unknown
   rights to pending. Keep a record of failures and duplicate links.
2. **Group related material.** Link byte duplicates, near-identical page
   images, reprints, alternate captures and PDF/DOCX pairs. Review uncertain
   matches. Split by independent book, author or writer, template and source
   family as applicable. Inherit the parent's split for every derivative.
   Quarantine conflicts with held-out material using existing manifests.
3. **Inspect eligible pages.** Classify each page as text, image only,
   mixed, blank, unreadable or pending. Test Unicode extraction, Bengali
   shaping, reading order, embedded OCR layers, digit scripts, leading
   zeroes and agreement with the rendered ink. Compare samples by source
   and layout. A selectable text layer can contain incorrect OCR or legacy
   font codes. Track verified text and verified geometry separately.
4. **Correct references.** For cleared scans, use a private annotation
   queue with a second reviewer for disputed words, numbers and boxes.
   Preserve the original, corrected text, polygons, reading order and
   adjudication history. Keep benchmark references independent of candidate
   outputs. For example, changing `০০৭` to `৭` or `007` fails exact matching.
5. **Acquire only missing coverage.** Prioritize cleared original files
   paired with physical scans or phone photos. Seek mixed-script forms,
   financial tables, government notices, unfamiliar type, degraded copies,
   handwriting and columns. For online material, check the terms for each
   edition, record the URL and retrieval receipt, then validate downloads
   before admission. Public availability alone leaves training rights open.
   Reserve never-online pages separately to test generalization.

The earlier 10,000-page collection idea is a planning scenario. Allocate
by source diversity and verified references. Keep at least 500 fresh
printed pages sealed for the [pilot](ACCEPTANCE.md). Development,
calibration, research testing and pilot sources must be disjoint.

## Virtual scanner experiment

**Question.** Does training with calibrated scanner effects improve exact
word recognition on unseen physical scans without losing numbers?

* **Inputs.** Use cleared digital originals with verified references.
  Render PDFs with a pinned renderer. Use Pango and HarfBuzz for newly
  typeset Bengali. Record fonts, DPI, seed, source hash and transform
  parameters. Pair about 20 pages with real scans and phone captures
  for calibration under O-01. Keep these out of the transfer test.
* **Generation.** Begin with a clean control and a single calibrated
  degradation recipe. Candidate effects include downsampling, ink spread,
  blur, streaks, compression, skew, perspective, shadows and bleed-through.
  Transform polygons with the pixels. Mark clipped or obscured text for
  review and reject invalid geometry. Inspect conjuncts, punctuation and
  numerals at output size. Eight views of one page still count as one source.
* **Comparison.** Match parent model, training sources, example count,
  seeds and compute between clean and augmented arms. Evaluate each once
  on fixed, separate real development captures using the existing scorer.
  Report exact words, exact and extra numbers, added words and failures by
  document. Predeclare margins, sample size and uncertainty rules.
* **Stop.** Reject a recipe that misses the word gain or numeric safeguards.
  Require confirmation on fresh physical sources before scaling. The
  [previous blur recipe](../results/REAL114.md) lost 30,918 words and
  819 numbers across six paired fits. Synthetic gains alone cannot establish
  transfer.

## Hybrid OCR experiment

**First question.** Can another reader recover enough of the primary
reader's mistakes to justify an extra call? Use only verified archived
[Real 118](../results/REAL118.md) and [Real 119](../results/REAL119.md)
development predictions. Reconcile all four readers against 2,459 crops,
20,206 words and 298 numbers before comparing them. Stop if crop IDs,
references, order or scores cannot be reproduced.

1. Compare each reader alone. Count shared errors, unique recoveries,
   regressions and extra emissions. Use the existing scoring alignment.
   Report a reference-assisted best choice of one whole reading per crop
   as an optimistic bound for that routing rule. Keep lab-only readers
   separate from eligible candidate comparisons.
2. If the bound warrants a study, lock one selector using only information
   available at inference. Compare primary alone, always calling both and
   selective fallback on separate sources. Calibrate scores per reader.
   A router may use layout, script or image quality. Never select a reading
   by looking at its reference during evaluation.
3. Measure exact words and numbers, silent errors, extra readings, complete
   pages where geometry exists, referrals, calls, GPU time and latency.
   Predeclare a minimum gain and ceilings for regressions and cost. Stop
   if gains vanish on fresh documents or exceed the budget.

Document Reader owns crops, source positions and review. Preserve each
engine's original reading and native evidence. Keep text-only alternatives
as suggestions. Conflicting numbers require review. Agreement still left
[53 silent numeric errors](../results/REVIEW81.md) in a related-reader
study. Budget the entire page before fan-out. [Call budget study](../results/READER-BUDGET103.md)

## Execution and tooling

Use the workstation for development, submission and compact receipts.
Plan CPU-heavy processing and storage on the two compute servers where
access and source restrictions permit. One coordinates offline jobs,
cataloguing, fusion and scoring. The other prepares data and runs
validation. Schedule OCR specialists and larger models on available GPUs
after checking reservations and memory. Verify private writable storage
and transfer permissions first. Keep machine assignments, service state
and restart instructions in private operations records.

| Need | Start with | Expand when justified |
| --- | --- | --- |
| Reproducible jobs | [Offline runner](OFFLINE-JOBS.md), private manifests, existing scorers and receipts | DuckDB and Parquet for joins, MLflow for comparisons, DVC for private versioning |
| Annotation and inspection | Small reviewed sample with corrected references | Label Studio for annotation and FiftyOne for visual error review |
| Rendering and layout | Existing renderer and page preparation controls | PDFium, OpenCV and Augraphy for simulation. Compare Kraken or Docling for layout failures |
| Workflow | A resumable Python DAG with separate inputs, outputs and validation per stage | Dagster for recurring dependencies, Ray for distributed execution if measured queues warrant it |
| Operations | Record CPU, RAM, GPU memory, duration and throughput per job | Prometheus, Grafana and DCGM Exporter for shared monitoring |

Reuse completed receipts only when input, code and configuration hashes
match. Write retries to fresh private output directories and publish a
completion receipt only after validation. Keep raw pages, weights, logs,
private locations and predictions outside Git. Live access goes through
[AI Gateway](MODEL-OPERATIONS.md) with separate package and owner approval.
