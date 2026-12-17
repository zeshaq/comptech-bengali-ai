# Study 67 · full-page handwriting crops before recognition

## Fixed comparison

Use only the [sealed internal training pages](PAGE67.md), receipt
`13be44c31a98c1f05114663ad0de60ac49f73d2182f76a8327e269364d9276e9`.
The 33 grayscale PNGs are sensitive. BN-HTRd v4 is by Md Ataur Rahman
et al., [source](https://doi.org/10.17632/743k6dm543.4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This further
derivative deskews, crops, resizes and pads selected training scans.
Keep the attribution and change record with the private stage. This
is a repeated internal diagnostic. No official test or validation pages,
transcriptions, models, recognition results, services or remote calls
enter this step.

Freeze the following three routes before detection. Use the same pixels
for each. Neither automatic method receives reference geometry or any
result from the other method. Preserve every occurrence, including empty
routes, in its original order. Never choose a route by agreement.

* **direct** takes all 706 half-open reference boxes in annotation order
  from the unrotated grayscale PNGs, including four without transcriptions.
  These are known locations. Compare them separately with the earlier
  JPEG-derived inputs when studying recognition loss.
* **v3** uses the original `segment_lines` and `crops` without options.
* **v5** uses the default `segment_lines_v5` and `crops_v5`, including
  its own table fallback and rule removal.

Use CPU OpenCV 5.1.0 with one thread and OpenCL disabled, Python 3.12.3,
NumPy 2.5.5 and Pillow 10.2.0. Expand the full grayscale raster to three
identical BGR channels. Use the detector files from `b27c12c` in
`scan-service/app/` with no preprocessing, angle overrides or postfilter.

| File | SHA-256 |
| --- | --- |
| `segment.py` | `5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b` |
| `segment_v5.py` | `134ae89f1bccf351380cb61c684791a693a41b973098401572d7a93997262a3f` |

## Geometry and pixel checks

Keep the original `box_r`, rounded `poly`, optional `cell`, angle, size
estimates, debug flags and any mask dimensions and digest. Check every
returned crop byte for byte against the full-resolution deskewed canvas
with nearest-neighbor rule masking if applicable. Verify the channels
are still identical. Preserve the effective integer slice endpoints if
NumPy truncates an upper bound at the canvas edge. Reject empty slices
or any unexplained mismatch. Do not crop again to observed ink.

Use the [grid experiment's pixel-edge convention](../../eval/grid62_stage.py).
For a deskew matrix mapping pixel centers, invert the full-resolution
matrix to get `A, t`. The inverse for pixel edges maps point `p` to
`A (p − 0.5) + t + 0.5` in both coordinates. Apply it to all four effective
crop corners in order from upper left around the deskewed rectangle.
Store this unrounded, unclipped footprint as `quad`. Rotation may include
white padding beyond the original image. Retain and count such cases.
A reported polygon can differ from the actual sampled footprint.
This stage performs no matching, metric selection or geometry scoring.

## Input contract and later accounting

For a crop of width `w` and height `h`, set `natural` to
`max(1, round(48*w/h))` using Python rounding. Choose the first width
in 512, 768, 1024, 1280, 1536 that can accommodate `natural + 16`.
Use the [original line preparation](DATA.md) with grayscale LANCZOS,
white paper, eight pixels left and at least eight right. If `natural`
exceeds 1520, retain geometry and mark the occurrence unsupported with
null bucket and slot. No squeeze, split, substitution or prediction.
A missed reading remains a miss. A box without a transcription has no
text target and must never be counted as a correct blank.

Deduplicate only byte-identical final padded rasters within each bucket
across all three routes. Sort unique rasters by raw-byte SHA-256 and assign
zero-based slots. Keep all occurrences for later accounting regardless
of this physical reuse. In the blind `inputs/` directory write just
`images_W.npy` for each nonempty width (C-order uint8, N × 48 × W,
NPY 1.0) and a flat `hashes.json` mapping each filename to SHA-256.
Do not include the private roster or summary in inference inputs.

The workstation-only `routes.jsonl` has one record per page with `id`
and `routes`. This anonymous page digest is the sole join to the original
private stage. Index `routes[method]["crops"]` by occurrence order. Each
one-based `ordinal` is local to the route. Each entry includes `quad`,
`box_r`, `poly`, `natural`, `unsupported`, `bucket`, `slot` and local
pixel and padded digests. No writer, wording flag or source name is
copied. A trusted `summary.json` digest binds the roster, array checksums,
environment, sources and aggregate counts.

## CPU reproduction

Use an owner-only parent outside Git. Set `PY` to the offline benchmark
Python, `LAB` to the private lab and `PIN` to the independently retained
receipt digest for replay.

```sh
umask 077
export PYTHONPATH=/usr/lib/python3/dist-packages
"$PY" -B -m unittest discover -s eval -p test_hand_layout67.py
set -- "$LAB/hand-page67" "$LAB/hand-layout67"
"$PY" -B eval/hand_layout67.py "$@"
"$PY" -B eval/hand_layout67.py "$@" --verify "$PIN"
```

The first staging command requires a fresh output. The replay rebuilds
the full comparison and checks every byte. For a sealed inventory check,
`hand_layout67.verify(folder, pin)` accepts a path and the trusted
receipt SHA-256. It returns the private records in page order and does
not rerun the detectors.
