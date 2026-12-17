# Reading printed words in small synthetic grids

## Separate evaluation protocol · 17 December 2026

The [geometry study](OCR-SMALL-GRID.md) already measured layout on these
48 invented pages. Keep that challenge result and its development-only OCR
experiment intact. This follow-up fixes one recognizer, both detectors and
the scoring rules before collecting readings. No training, tuning or model
selection. The two routes are Bengali AI scan-service default v5 and the
complete offline small-grid alternative including all deferrals. Both use
the same page pixels. Document Reader participates only in a separate
local check of individual crop content.

### What is frozen

The [new evaluator](../eval/grid_recognition.py) verifies source hashes and
replays the old `f21858d` comparison, checking every aggregate against its
published JSON before exporting anything. Each measured crop must be the
exact integer slice of its original full-resolution deskewed canvas, with
no mask and identical channels. Use those grayscale bytes in lossless
Reader PNGs. Preserve every occurrence with a fresh local crop version.
Only send the sorted five-field blind manifest and its PNGs to the
unchanged [syllable-27 observer](../finetune/printed_words/observe_confidence.py).
Identical PNGs share a single reading. Keep the page references, versions,
order, transforms, route decisions and aggregate lock local and outside Git.

| Scope | Pages | Lines | Words | v5 calls | Trial calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tables | 28 | 241 | 490 | 119 | 201 |
| Controls | 20 | 92 | 232 | 48 | 48 |

The 416 logical calls reduce to 241 distinct crops. Include all 20
activated tables, eight deferred tables and 20 deferred controls.
The four blank controls have zero calls. Count them separately, with
no credit for recognized pages or accepted content. Include every
reference on each positive page even after a miss or content failure.

Only 26 distinct line strings and 54 word types occur on the tables.
They contain 56 digit words and eight conjunct occurrences. The used
characters are covered by the chosen Hind Siliguri and Noto Sans Bengali
faces and recognizer alphabet. Repetition tests location but limits
lexical variety. The fonts, sizes and grid shapes vary together.
This cannot establish unseen vocabulary, ASCII digit handling, general
conjunct coverage or performance on scanned documents.

### Counting correct readings

1. Verify the run summary, pinned checkpoint and configuration, blind
   identities, raw observation hashes, every measured extent, column gap
   and word region. Check the [confidence receipt](PRINTED-CONFIDENCE.md)
   and recompute scores with the frozen coefficients. Missing or changed
   artifacts invalidate the run. Never filter readings by score.
2. Each nonempty extent emits one line in detector order, with observed
   words joined by one space and no edits. Retain empty readings.
   Transform half-open extents and word rectangles to original page
   polygons through the actual crop offset and inverse deskew, converting
   OpenCV pixel centers to pixel edges. Rounded detector polygons remain
   specific to the old geometry check.
3. Assign lines and words independently over each original page, using
   only polygon IoU ≥ 0.5. Within connected components maximize match
   count, then total IoU, then prefer earlier index pairs. Compare exact
   raw text only after assignment. Count misses, wrong readings, extras,
   duplicate eligible proposals, inversions and ordered exact pages.
   A merged line can still recover individual words. For every gold
   digit word check script-sensitive and value-only digit sequences,
   retaining zeroes. Track extra digit regions separately.
4. A joint line needs exact line text and all its own positioned words
   exact in order, with no extras. A complete page needs every occurrence
   and every reference line and word correct in order. For ownership,
   also require the physical anchor, span and within-cell line index,
   the whole crop inside that cell and all reference words inside the
   crop. Require all the indicated lines in order for each nonempty cell
   and anchor row. Track empty cell tags separately. Structural completion
   additionally requires the original layout checks, all owned lines,
   cells and rows and no tagged empty slots. The eight surrounding lines
   count for page completion without becoming table cells.
5. Repeat the metrics after [Reader content checks](../eval/reader_line_content.py)
   at `0f0e18c`. Each crop is an independent local one-line page with
   identity placement. If any crop fails, withhold the entire original
   page in this second view. Keep raw errors, rejection reasons and
   withheld line counts visible. Original-page projection and this
   all-or-nothing rule belong to the study. There is no Reader table
   detector, served request, usage estimate or Gateway result here.
6. Pool counts across all tables, all controls and each condition.
   Compare hits on the same page and reference before pooling gains
   and losses. Verify deferred hits stay identical. Report both
   denominators and logical calls alongside the shared inference count.

### Reproduction

Use system Python 3.12 with Pillow 10.2.0. Stage and verify also require
OpenCV 5.1.0 and NumPy 2.5.5. Set `SOURCE` to the original private study
directory containing `challenge/` and `f21858d-challenge.json`. Use a
fresh `STAGE` outside Git in an owner-only directory. Each new stage
gets a fresh version nonce and lock. The PNG and manifest bytes must
remain identical. To replay an existing stage, skip creation and verify
against its recorded lock.

| First stage | SHA-256 |
| --- | --- |
| `inputs/manifest.jsonl` | `7e1330486cb075ec13310446dc20e2c6a627ef4be8765806829f5ea4041549da` |
| `routes.jsonl` | `3455b6884d6939d7d3fa3725423469205ad27a498e710e8927e296dfa0ad01f1` |
| `metadata.json` | `81700d1253e6f86a0d2fa88612db1c8e057c4d6bb45e92dc8bc88c631c822db0` |

```sh
python3 -B -m unittest discover -s eval -p test_grid_recognition.py
python3 -B eval/grid_recognition.py stage "$SOURCE" "$STAGE"
python3 -B eval/grid_recognition.py verify "$SOURCE" "$STAGE" --lock-sha "$LOCK"

# Once the unchanged observer has returned its private run directory
COEFF=e3c2ee9a15fab3e56ed5069ce9210aec49faa99189798b4c6d651838336e1d61
INPUTS=7e1330486cb075ec13310446dc20e2c6a627ef4be8765806829f5ea4041549da
python3 -B eval/printed_confidence.py apply "$STAGE/inputs" "$RUN" "$MODEL" "$COEFF" "$SCORES" --inputs-sha "$INPUTS"
python3 -B eval/grid_recognition.py score "$STAGE" --lock-sha "$LOCK" \
  --observations "$RUN/observations.jsonl" --scored "$SCORES/scored.jsonl" --model "$MODEL"
```

## First recognition results · 17 December 2026

**The trial read 11 of 28 tables completely in order. Default v5 read
none completely.** The trial identified the structure of 20 tables, but
nine of those still had recognition errors. It deferred all eight tables
with tilt or surrounding text. Neither route completed any of those eight.
Keep the alternative offline. These results do not support changing the
default detector or approving a Reader or Gateway deployment.

### Where the readings changed

Each condition has four pages. Arrows show v5 → trial, with the shared
reference count after the slash. A single count means the totals are equal.
Calls count crop occurrences. Complete pages require ordered lines **and**
their positioned words. Digits count exact sequences including script.

| Raw readings | Calls | Exact lines | Exact words | Exact digits | Complete pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 12→34 | 0→27 / 34 | 51→60 / 68 | 2→3 / 5 | 0→2 |
| Faint rules | 12→34 | 0→27 / 34 | 59 / 68 | 7 / 9 | 0→2 |
| Empty cells | 12→26 | 3→19 / 26 | 38→44 / 52 | 3→5 / 6 | 0→2 |
| Spanning cells | 15→27 | 4→21 / 27 | 42→47 / 54 | 2 / 3 | 0→3 |
| Wrapped lines | 32→44 | 19→38 / 44 | 72→81 / 88 | 6→8 / 9 | 0→2 |
| Tilted | 16 | 0 / 34 | 47 / 68 | 6 / 11 | 0 |
| Surrounding text | 20 | 6 / 42 | 75 / 92 | 10 / 13 | 0 |
| **All 28 tables** | **119→201** | **32→138 / 241** | **384→413 / 490** | **36→41 / 56** | **0→11** |
| Notice | 12 | 8 / 12 | 44 / 48 | 2 / 3 | 2 |
| Ruled | 12 | 6 / 12 | 38 / 48 | 4 / 6 | 0 |
| Open grid | 12 | 0 / 34 | 46 / 68 | 2 / 6 | 0 |
| Detached rules | 12 | 0 / 34 | 51 / 68 | 5 / 6 | 0 |
| Blank | 0 | — | — | — | 0 |
| **All 20 controls** | **48** | **14 / 92** | **179 / 232** | **13 / 21** | **2** |

On the 20 replacements, exact lines rose from 26 to 132 of 165 and words
from 262 to 291 of 330. Of the 107 newly exact lines, v5 had missed 101
and misread six. Of 31 newly exact words, it had missed 19 and misread 12.
The trial lost one previously exact line and one word on grids with empty
cells, plus one word on spanning grids. All three remained located but
were read incorrectly. The 28 deferrals preserved every crop and match.

Every exact line also had its own exact positioned words in order.
The trial met the stricter ownership test on **132/233** cell lines,
**122/223** filled cells and **40/84** anchor rows. All 11 complete
tables passed the structural checks. No empty cell was tagged across
eight opportunities. V5 supplies no cell, span or part labels here, so
it cannot receive ownership credit. Ordinary page completion above
does not require those labels.

### Raw and Reader content checks

Reader accepted 118/119 v5 and 200/201 trial table crops, and all 48
control crops per route. On both routes, one empty word in the same
tilted table caused the study to withhold three lines and 14 predicted
words. All six reference lines and 12 words stayed in the denominators.
The tilted group fell to 36/68 exact words and 5/11 exact digit sequences.
Every other condition was unchanged. All calls passed on 27/28 tables
per route, including many with incorrect text. A calibrated score estimates
the correctness of an emitted region. It cannot account for missed fields.

| Tables only | Emitted | Located | Exact | Located but wrong | Missed | Extra | Inversions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw lines | 119→201 | 43→173 | 32→138 | 11→35 | 198→68 | 76→28 | 5→0 |
| Content lines | 116→198 | 43→173 | 32→138 | 11→35 | 198→68 | 73→25 | 5→0 |
| Raw words | 565→520 | 443→469 | 384→413 | 59→56 | 47→21 | 122→51 | 88→0 |
| Content words | 551→506 | 432→458 | 373→402 | 59→56 | 58→32 | 119→48 | 88→0 |

The controls had 68 missed lines, 24 extra lines, 20 missed words and
53 extra words per route in both views. The four blanks made no calls.
Neither route had duplicate eligible proposals. Content checks preserved
the paired gains, losses and page totals. Exact table digit sequences
after withholding rose from 35 to 40 of 56. For the 25 leading-zero
targets the figures were 14→17 raw and 13→16 after withholding. Value-only
counts matched script-sensitive counts throughout. Two raw v5 digit hits
still contained other text errors, giving 34→41 exact whole words among
the 56 digit targets. Unmatched predictions containing digits fell from
85 to 30 raw and from 84 to 29 after withholding. A further 5→2 matched
words contained unexpected digits in both views.

### Measurement and verification

The 167 v5 and 249 trial occurrences used 164 and 161 distinct PNGs
respectively, with 84 in common. The observer read the union of **241**
once. On the 20 replacements alone, the trial reused 77 distinct PNGs
across 165 calls. Its 33 incorrect lines there came from 15 distinct
images. Repeated occurrences test placement and order and cannot be
treated as independent samples.

One warm L40S pass took 0.2753 s across seven batches of 32 and one of
17, or 875.3 distinct crops/s. Nearest-rank p50 and p95 batch times
were 34.35 and 47.99 ms. With only eight batches the latter is the
maximum. Peak PyTorch allocation was 328.0 MiB and reservation 1,102 MiB.
Timing included PNG loading, ink measurement, inference, observation
capture and synchronization. It excluded model load (0.1601 s), warm-up,
layout, file output, score calibration and Reader checks. The pooled pass
cannot establish a speed difference between routes or service latency.

All 11 new tests passed at `546638e`. The replay checked the pinned
detector sources, manifests, hashes and original geometry. The score CLI
verified the locked routes and inputs and recomputed calibrated scores.
An independent CPU review reproduced all 14 aggregate groups in both
views, reconstructing 1,028 gaps, 978 regions and all 416 crop footprints.
OpenCV polygon intersections gave the same assignments, with no competing
eligible matches and a minimum distance of 0.00331 from the IoU cutoff.

| First run | SHA-256 |
| --- | --- |
| Syllable-27 checkpoint | `ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2` |
| Observer summary | `fa970328f7f0bd557a2a3a11a0e3efdcf2ddd626e880d0e4447f7335b92fb9ad` |
| Observations | `88c6060f591b20a2976f2c128ea53c9c8cc3e6747e219b50ea009e41303fffbb` |
| Calibrated scores | `fdcc47a34a325806d1edb95da0d93292e0521075030d29540f8acffd9a9d7f7b` |
| Calibration receipt | `04277245b1223f9354a58005c5fcc46f245a6b12ef3bbdcdf8a7047f3be06ab2` |
| Aggregate JSON | `c5288a06c487f7c363c946f2b2a6a1c2a492619ac557bff5d182a4d5eeeef100` |
