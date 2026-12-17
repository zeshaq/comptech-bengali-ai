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
