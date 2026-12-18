# Training pages for an offline handwritten line detector · study 74

This is a **training-only** data stage. It supplies original line rectangles
and two fixed image channels for a new detector. It runs no detector,
recognizer or model. Keep all scans, derivatives, hashes of individual
inputs and row-level ledgers on the private workstation. Removing filenames
does not make handwriting safe to publish.

[BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) by Md Ataur Rahman
et al. is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected training folders, decoded grayscale pages, derived two
downsampled channels and projected the supplied line annotations to integer
pixel edges. Keep that attribution and change history with the derivatives.

## Independent roster and replay

1. Verify the [47 training receipt](DATA.md), training manifest, index,
   split, original staging scripts and [integrity check](../bn_integrity.py).
   Discard the transcription suffix before parsing each manifest header.
   Reconstruct the folder ranking used in 47 by SHA-256 of the original
   prefixed tag. Exclude the first eight folders in full. Check every fit
   slot, reject reserved pages and both sides of every [known page
   shift](../../results/BN-CROP-AUDIT.md). The remaining 127 folders
   contain 11,234 linked JPEGs on exactly 619 distinct scans.
2. Verify the aggregate digest of the lexicographically sorted fit page
   names before probing any source. Probe only exact approved basenames
   with the supported suffixes. Require a single regular file per scan
   and its numeric annotation. Never enumerate source folders. Pin the
   ordered aggregate of scan and annotation digest pairs before decoding.
   Neither labels nor diagnostic arrays are inputs.
3. Check Pillow and OpenCV dimensions and decode BGR at original resolution.
   All 619 scans are single-frame RGB JPEGs. One scan has undefined EXIF
   orientation 0. Require byte-equivalent color pixels with and without
   OpenCV orientation handling on that scan. Its 24 linked patches also
   pass the same byte checks as the remaining scans.
4. In original nonempty row order, truncate the normalized center and
   extent projection with `int((cx ± w/2) * W)` and the analogous vertical
   expression. Require nonempty, in-bounds integer rectangles after
   truncation. Keep every valid rectangle in original order. No clipping,
   class filtering or sorting. All 151 fractional edge overruns still
   project in bounds.
5. For every linked one-based ordinal, check the archived training JPEG
   digest and require default OpenCV `.jpg` re-encoding of the BGR patch
   to reproduce every byte. Verify its width bucket against 47. Keep
   interior gaps and trailing unlinked ordinals as geometric targets.
   They provide no transcript or evidence of a blank. Only produce
   features for a page after all its linked crops pass.

## Artifact contract

[features(gray)](../../eval/hand_fit74.py) takes an unrotated, full
two-dimensional OpenCV `uint8` grayscale image. Use a single OpenCV CPU
thread with OpenCL disabled. Convert BGR by `COLOR_BGR2GRAY` before calling.
Compute both channels at original resolution, then resize each independently
to **width 128, height 768** using `INTER_AREA`, even for the smaller scans.
The fixed output stretches both axes independently. No threshold, deskew,
denoising, cropping, margin or geometry input is used.

1. Grayscale darkness is `255 - gray`.
2. Local dark contrast uses a Gaussian blur with automatic kernel,
   `sigmaX = max(1, 0.012 * min(height, width))` and `BORDER_REFLECT_101`.
   Apply saturating `cv2.subtract(blur, gray)`, then
   `cv2.convertScaleAbs(..., alpha=2.0)`. Bright deviations therefore
   contribute zero.

The stage has exactly three owner-only files outside Git.

| File | Content |
| --- | --- |
| `cues.npy` | C-order `uint8` of shape `(619, 2, 768, 128)`. Sort by unique ascending SHA-256 of each raw C-order two-plane array. |
| `geometry.jsonl` | One record per row of the array, with exactly `width`, `height`, `folder_group` and `boxes`. The anonymous group is the remaining 47 hash rank from 0 through 126. Each box is an original-pixel integer half-open `[left, top, right, bottom]`. |
| `summary.json` | Aggregate checks and attribution, preprocessing and source identities, file digests and package versions. |

A projected horizontal edge is `128*x/width`, and a vertical edge is
`768*y/height`. The ledger retains original coordinates so later research
can choose a mapping without compounding integer rounding. Group by whole
folders for any training-internal development split. They are proxies
for writers. No validation, test or diagnostic images enter this stage.

## Geometry checks and limits

| Aggregate | Count |
| --- | ---: |
| Pages with every ordinal linked / remaining pages | 590 / 29 |
| Total rectangles / linked JPEGs verified | 11,283 / 11,234 |
| Interior ordinals without a linked JPEG / affected pages | 25 / 8 |
| Additional trailing ordinals without a linked JPEG | 24 |
| Landscape pages / rectangles there | 15 / 155 |
| Rectangles touching a page boundary / taller than wide | 442 / 1 |
| Intersecting rectangle pairs / pairs with IoU ≥ 0.5 | 7,607 / 4 |
| Adjacent nonincreasing top edges | 14 |
| Pages with descending center pairs / all center inversions | 4 / 19 |
| Repeated center slots at vertical strides 1, 2, 4, 8 and 16 | 0, 2, 2, 2, 10 |

A center slot is `floor((top+bottom)*768 / (2*height*stride))`.
Count each box beyond the first per slot and page. Four adjacent gaps
between sorted centers are below 8 projected rows, and 50 are below 16.
Both members of every pair with IoU ≥ 0.5 have byte-verified links.
The one taller-than-wide rectangle lacks a linked crop. All targets remain
present. A single center per coarse slot, aggressive suppression or a
strict top-to-bottom reading rule could lose annotations. Rectangles
may contain ink from neighboring lines. Their correctness and reading
order are separate questions from byte linkage.

An independent reconstruction from the pinned fit metadata and numeric
annotations matched all 619 anonymous geometry records and 11,283 boxes
as a multiset. For 24 samples chosen by a second deterministic hash order,
an independent integer subtraction, scaling and saturation calculation
reproduced both image planes byte for byte. Looking up each pair by its
raw SHA-256 also confirmed the correct geometry row in all 24 cases.

## Local reproduction

Use the pinned local benchmark Python with Python 3.12.3, Pillow 10.2.0,
NumPy 2.5.5 and OpenCV 5.1.0. Set `DATA` to the approved dataset root,
`LAB` to the private lab and `OUT` to a fresh directory there. The final
command rebuilds in memory from the approved sources and compares every
byte to the sealed stage. For a stage-only check call
`hand_fit74.verify(root, pin)` with a `Path` and the trusted receipt
digest. It returns `(cues, records)` without opening any original data.

```sh
umask 077
export PYTHONPATH=/usr/lib/python3/dist-packages
"$PY" -B -m unittest discover -s eval -p test_hand_fit74.py
set -- "$DATA" "$LAB/verified-full/train" "$LAB/lines47" "$OUT"
PIN=$("$PY" -B eval/hand_fit74.py "$@")
test "$PIN" = e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73 || exit 1
"$PY" -B eval/hand_fit74.py "$@" --verify "$PIN"
```

| Input or artifact | SHA-256 |
| --- | --- |
| Original 47 receipt | `e4d31d740fd1c23366b01b39245df986ec5257c6aa677435046474af6a8b32df` |
| Sorted page allowlist | `df0c2b496a723f7fa41fee3e07776bd09faad48c12beacc92bf94cd538fb2a14` |
| Ordered scan and annotation pairs | `ca19f822a07080ffc00262a941bc9f2cabde1917769cdaed1e16b7f0c39b7bd4` |
| Stage script | `b6ae8be2b6754666f5d24ae0112b8f843962069871c09616d643cced92b1cf9a` |
| Feature array | `662d1996ed6b7a12780607e8dffcd41f6c33a151ba9ba3b6de33966c34a0e890` |
| Geometry ledger | `24de5c090fcad44881f9af2d10d216df5c0dc3a58372a6c21dbe5296fc4786e1` |
| Stage receipt | `e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73` |

The aggregate source pins use compact JSON arrays without a trailing
newline. The paired digest rows contain lowercase SHA-256 hex in
[scan, annotation] order, sorted by the private page allowlist.
