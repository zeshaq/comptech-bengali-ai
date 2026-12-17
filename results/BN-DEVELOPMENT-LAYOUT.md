# From verified BN-HTRd lines to automatic page crops

## Development protocol · 17 December 2026

Does adding a little vertical context to a fixed detection help read
handwritten lines? Keep the existing v1 model as the historical control.
Freeze preprocessing and comparison rules before inference. The primary
comparison uses the same v5 detections, assignments, order and number of
calls. Keep real page transcripts diagnostic and out of model selection.

The [CPU evaluator](../scan-service/eval/bn_development.py) accesses
only the 29 development scans named by the [verified split](BN-CROP-AUDIT.md),
their line rectangles, the 499 pinned development JPEGs and two training
manifests for overlap checks. It derives no labels from a detector.
The four development writer folders share no folder, line ID or JPEG hash
with the 135 training folders. This cannot establish individual authorship
or rule out prior training exposure in v1.

All **499 JPEGs** reproduced byte for byte from the stated scans and
half-open rectangles. All 500 annotation rectangles have increasing
top edges and center heights in ordinal order. One page has one unlabeled
interior rectangle among 20. Retain all 29 pages for geometry and all
499 labelled lines for line scores. Only **28 pages with 480 labels**
enter joined transcript scores. Do not fill the unknown ordinal, infer
a label or shift any other line. Agreement between files cannot establish
the correctness or exhaustiveness of the transcripts.

## Five views

* **JPEG** decodes each verified line with the benchmark's Pillow RGB
  conversion. **Source** takes the same box directly from its original
  scan. Encoding the resulting pixels as lossless PNGs isolates the
  effect of the extra JPEG encoding.
* Run unchanged [v3](../scan-service/app/segment.py) and
  [v5](../scan-service/app/segment_v5.py) separately on the source scans.
  Keep deskew, masking, order, missed lines and extra crops.
* **Context** uses v5 with a vertical extension of at most one eighth
  of each detected crop height per side, rounded down. Stop at the image
  boundary or half the free vertical space to a crop sharing any columns.
  Do not extend into a neighbour or increase an existing overlap. Check
  the entire original detection inside each new crop for pixel equality.
  Neither annotation nor text enters detection or extension.

Use the inverse of each actual full-resolution deskew to map crop edges
back to original page coordinates. Match to the 500 rectangles by polygon
IoU ≥ 0.5, maximizing one-to-one count then total IoU, with earlier index
pairs breaking ties. No text participates. Match the two reference views
by physical ordinal. This overlap check uses padded rectangles, which
cannot establish intact word ink or the absence of adjacent characters.

| Automatic view | Crops | Matched | Unmatched crops | Missed boxes | All boxes in order, no extras |
| --- | ---: | ---: | ---: | ---: | ---: |
| v3 | 519 | 483 | 36 | 17 | 15 pages |
| v5 | 525 | 483 | 42 | 17 | 15 pages |
| Context | 525 | 480 | 45 | 20 | 13 pages |

Context changed 169 crops and lost three geometry matches. None of the
three automatic views matched the unlabeled box. Report the geometric
losses even if larger crops help transcription. Two controls of 499
plus the three automatic views give 2,567 logical calls. Identical PNG
bytes share one prediction across every occurrence.

## Reading and scoring

Use a single reserved L40S with the pinned [ordinary benchmark](../docs/OCR-BENCH.md),
stock v1, RGB `OCR:`, seed 42, greedy BF16, SDPA, dynamic cache, batch
eight and a 256-token cap. One run covers 1,698 blind images in hash
order. Each row retains only `id`, `img`, `image_sha256`, `width` and
`height`. Verify any additional model or adapter identity independently
before running it. Keep results, page references, writer associations
and occurrence mappings on private storage.

* Compare **fixed minus v5** first. This reuses every original v5
  assignment when scoring context, including the 154 matched crops
  whose pixels changed. Report that subset separately. Also report
  **context minus v5** after independent geometry assignment.
* Use [handwriting normalization](../eval/hw_score.py) on each side,
  preserving digit script. Count all edits, empties, caps, exact
  completed responses, conjuncts and changes in ordered digit sequences
  and decimal values. A missed line contributes an empty hypothesis.
  Extra crops count in geometry and in every complete page join. Join
  each side separately with single spaces before normalization. The
  complete pages contain 18,583 code points, 11,938 graphemes and 2,946
  words. Line and page denominators differ.
* The 499 lines have 11,850 graphemes and 919 conjuncts. Use the
  [existing normalized wording pools](OCR-VERIFIED-TRAINING.md). Of
  these, 23 occur in small, 31 only in full and 445 in neither. Also
  report 413 lines with 10,369 graphemes in neither that pass a stricter
  [phrase filter](../eval/bn_unused.py). Check against verified full
  training only. Exclude any line touched by a matching five-word window
  or fully matched shorter phrase. Never bridge gaps in ordinal numbering.
  Prior exposure through historical weights remains possible.
* Show per-folder and pooled results, leave-one-folder-out changes,
  gains, losses, capped-item contributions and descriptive 95% intervals
  using 2,000 paired resamples of the four folders, seed 1217. Report
  all runtime figures on the union, with no inferred per-route timing.

## Replay

Use Python 3.12, Pillow 10.2.0, OpenCV 5.1.0 and NumPy 2.5.5 to stage
and verify. Use a fresh owner-only destination outside Git. Stage once,
then rerun the verification command against the same files. Only
`inputs/` may leave the scoring workstation for the offline benchmark.

| Evidence | SHA-256 |
| --- | --- |
| Ordered list of scan and annotation digest pairs | `eada2730053316d1340b452165764a1ae1a38494456da61eed8f64f55a751cbe` |
| Development manifest | `00031f39eb22a49a530a1d0b929e379ab18da3a4e97ee7987b78af0eeaeb0521` |
| Blind manifest bytes | `525d8397fe6347499a75d59b7dafdd28120a20c827fd7e9ba0d9f4960b6ef559` |
| Benchmark JSON input digest | `a666bda03d8be81928ee88c6893b8f073f4c4253fd4bb06953293ac9cdb21600` |
| Local occurrence ledger | `2640b0dc0be6509cb12dffb3e3e0be633b1a183391ca045a21659dd948769e0e` |
| Local metadata lock | `d4fb90c0fd285c74ac991a9ab7d44d09e805f07a3459cc988bfd5d3fc1724a9f` |

```sh
umask 077
S=scan-service/eval/bn_development.py
python3 -B -m unittest discover -s scan-service -p test_bn_development.py
python3 -B "$S" stage "$STAGE" --root "$DATASET" --dev "$DEV" --small "$SMALL" --full "$FULL"
python3 -B "$S" verify "$STAGE" --root "$DATASET" --dev "$DEV" --small "$SMALL" --full "$FULL" --lock-sha "$LOCK"
# In the isolated runtime with the read-only blind images
python -B scripts/bench_ocr.py --model v1 --lab "$LAB" --input "$INPUTS" --batch-size 8 --out "$RUN"
# On the scoring workstation with the complete run directory
python3 -B "$S" score "$STAGE" "$RUN" --lock-sha "$LOCK" --model v1
```

Source material from Md Ataur Rahman et al., [BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include
automatic line segmentation, deskew, crop extension and PNG re-encoding.
Keep derivatives offline under the [project policy](../docs/MODEL-OPERATIONS.md).

## Development results

**Adding vertical margins increased errors.** With v5 assignments fixed,
the extended crops added 39 grapheme edits on 499 lines. All 39 were on
the 154 changed crops with a reference. Five improved, 18 worsened and 131
tied. Over those 3,450 reference graphemes the difference was +1.130
percentage points with a descriptive paired interval of +0.557 to +2.307.
Rematching lost three assignments, costing another 72 edits. This second
effect measures geometry as well as reading.

| Input | Unlocated labels | Exact / 499 | Edits / 11,850 | GER | Edits on 445 without shared wording | Edits on strict 413 | Conjuncts / 919 | Changed digit strings / values among 28 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| JPEG | 0 | 310 | 487 | 4.110% | 452 | 440 | 842 | 6 / 5 |
| Source | 0 | 312 | 492 | 4.152% | 457 | 445 | 842 | 5 / 4 |
| v3 | 16 | 299 | 817 | 6.895% | 698 | 667 | 834 | 4 / 4 |
| v5 | 16 | 298 | 807 | 6.810% | 688 | 657 | 834 | 4 / 4 |
| Context with v5 matches | 16 | 299 | 846 | 7.139% | 727 | 696 | 830 | 4 / 4 |
| Context rematched | 19 | 298 | 918 | 7.747% | 799 | 768 | 829 | 4 / 4 |

No joined page was exact under any view. The 28 complete pages are
scored in actual crop order, so added crops count even if unassigned.
Fixed and rematched context share the same transcript. A small apparent
advantage for v5 over v3 on lines reversed on complete pages.

| Input | Joined crops | Edits / 11,938 | GER | Word edits / 2,946 |
| --- | ---: | ---: | ---: | ---: |
| JPEG | 480 | 458 | 3.836% | 269 |
| Source | 480 | 463 | 3.878% | 269 |
| v3 | 495 | 616 | 5.160% | 315 |
| v5 | 499 | 670 | 5.612% | 330 |
| Context | 499 | 709 | 5.939% | 340 |

Of the 28 pages, v5 and v3 tied on 24, while v5 incurred 54 additional
edits on the other four combined. Relative to v5, context improved two
pages, worsened 12 and tied 14. The increase of 0.327 percentage points
had a paired interval of +0.055 to +0.752. Four development folders
offer limited evidence about other writers.

The 213 measured batches took 116.91 seconds, 14.52 unique crops/s
and 0.658 s per batch at p95. Peak allocated / reserved memory was
2,534 / 3,368 MiB. There were no empty or capped model answers. An
independent input reconstruction checked all 1,698 image hashes.
See the [order controls](BN-ORDER-CONTROLS.md) before attributing small
differences to pixel changes. The JPEG view has the same pixels as the
original 488-edit run but a different batch composition.

| Evidence | SHA-256 |
| --- | --- |
| Predictions | `9abd29f22a467a994ac257691e45aac25533486ff83eaee3aa28a87a781f0cb6` |
| Run summary | `a660d33777d77dad9630e9c37c858c064e9beea6802e9ff843e558f699f5d80f` |
| Scored report | `9a67086f7d3eca476fe4784668c9e3a979dc466dcceb776e3e44f367f63925b9` |
