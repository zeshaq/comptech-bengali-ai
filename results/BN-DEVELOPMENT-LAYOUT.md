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
