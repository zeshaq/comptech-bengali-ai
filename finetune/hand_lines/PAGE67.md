# Internal handwriting pages · study 67

This CPU stage links the 702 diagnostic lines used in [47](PILOT.md),
[56](DECODE.md) and [61](WRITER-VARIATION.md) to full scans. The eight
folders come from the **training partition only**. They proxy writers.
Results on these same lines have already been seen, so this is development
evidence. The stage runs no detector, recognizer or service.

[BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) by Md Ataur Rahman
et al. is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected a subset, decoded grayscale pages, projected the supplied
rectangles to integer pixels and linked them to earlier derived crops.
Retain attribution and the change history with private derivatives.
Keep all scans, ledgers, references and derived observations outside Git.

## Membership and source checks

1. Verify the [original stage receipt](DATA.md), training manifest,
   local index, source scripts and three diagnostic arrays. Choose the
   first eight original training folder tags in SHA-256 order with the
   original `bn-hand-lines-v1/` prefix. Verify the exact archived split,
   strict flags, all diagnostic slots and the 33-page allowlist hash
   before probing any scan. The staging code discards the transcription
   suffix of each manifest record before parsing its metadata.
2. Reject the [known shifts](../../results/BN-CROP-AUDIT.md) on either
   nominal or physical page and every reserved page. **Do not enumerate
   folders.** Five of the eight also contain a reserved page each.
   Probe only the exact allowlisted basenames with the supported JPEG or
   PNG suffixes, require single regular sources and pin the raw bytes of
   each scan and its numeric annotation before decoding.
3. Require normal orientation and matching Pillow and OpenCV dimensions.
   Use OpenCV color decoding. For each nonempty annotation row in file order
   convert the normalized center and extents by `int((cx ± w/2) * W)`
   and `int((cy ± h/2) * H)`. Verify nonempty in-bounds half-open
   rectangles after truncation. Five normalized right edges exceed 1
   by 0.0000005, with no integer overrun. Do not clip, round to nearest,
   filter by annotation class or sort the boxes by top edge.
4. For every linked one-based ordinal require OpenCV default `.jpg`
   encoding of the original color patch to match the pinned training JPEG
   **byte for byte**. Reopen that JPEG as Pillow L and reproduce its
   [48-pixel high model input](DATA.md) including both margins, resize,
   padded bucket and exact shuffled slot. Fail the stage on any mismatch.
5. Convert each whole source once with OpenCV BGR to grayscale. Write a
   lossless single-channel PNG without metadata and require an independent
   Pillow readback to match every gray pixel. Shuffle the lexically sorted
   sources with `Random("hand-page67-v1/shuffle")`. No page or geometry
   leaves the staging machine as part of this operation.

## Private interface

The only blind directory is `inputs/`. Its 33 PNGs occupy 32,120,947 bytes.
Each ordered `manifest.jsonl` row holds `id`, `img`, `image_sha256`,
`width` and `height`. The ID is the lowercase PNG SHA-256 and `img`
appends `.png`. Anonymous filenames remove source identifiers. Handwriting
in the scans remains sensitive.

`refs.json` stays on the workstation. It is an array in manifest order
with `id`, `width`, `height`, `group`, `complete` and `lines`.
Group is the zero-based folder rank in the earlier split. Each line has
a one-based `ordinal`, integer `box` as [left, top, right, bottom] and
`quad` as four [x, y] pixel-edge corners clockwise from top left.
Only labeled lines have `index` and Boolean `strict`. Index addresses
`line_pilot.reference(lab).lines[index]` directly, zero-based in ascending
(bucket, slot) order. The earlier pinned training manifest remains the
sole text source. No transcripts, source filenames or original folder
identifiers are copied to this ledger.

## Verified controls and limits

| Measure | Count |
| --- | ---: |
| Distinct scans / folder groups | 33 / 8 |
| Line rectangles / linked JPEGs / exact diagnostic slots | 706 / 702 / 702 |
| Strict wording subset / complement | 564 / 138 |
| Fully linked pages / linked lines there / strict there | 31 / 667 / 531 |
| Follow-on boxes without labels, across two remaining pages | 1 + 3 |
| Labeled boxes touching page edges | 35 |
| Labeled direct crops with any gray edge pixel below 128 | 603 |
| Pairs of intersecting integer rectangles / pairs with IoU ≥ 0.5 | 492 / 0 |
| Direct grayscale crops differing from the archived JPEG in L / after padding | 702 / 702 |

The supplied centers increase down each page. Adjacent top edges reverse
once on a fully linked page. Preserve ordinals. Rectangle contacts are
screening counts only. They cannot establish ink clipping or any word
position. Exact byte linkage verifies crop origin, not linguistic truth.
The four trailing rectangles without labels still count for geometric
matching. They have no text target and cannot be counted as blank.

Compare full-page detections against all 706 rectangles without consulting
recognized text. Retain the 702 labeled targets including misses and
the 564 strict flags for line diagnostics. Restrict joined text to the 31
fully linked pages across all eight groups. Retain unmatched detections
and reading order there. Include direct grayscale crops at the same
reference boxes as a separate control before attributing any degradation
relative to archived JPEGs to segmentation. Define any handling of oversized
automatic crops before inference. The size limits of the 702 original
arrays apply only to their replay.

The [internal models](DATA.md) used 11,234 other training lines from 127
folders. The strict flag still permits some wording overlap. Older full
BN rehearsal training included all 702 diagnostic crops. Its smaller
subset included 84 across all eight folders, including 64 strict. Keep
those models out of a comparison requiring this folder separation.

## Reproduction and checksums

Use owner-only directories outside Git, Python 3.12.3, Pillow 10.2.0,
NumPy 2.5.5 and OpenCV 5.1.0. Set `PY` to the pinned local benchmark
Python, `DATA` to the BN-HTRd Dataset root, `LAB` to the private lab and
`OUT` to a fresh destination. The local environment resolves the pinned
Pillow from the system packages. No network, GPU or new packages are needed.

```sh
umask 077
export PYTHONPATH=/usr/lib/python3/dist-packages
"$PY" -B -m unittest discover -s eval -p test_hand_page67.py
PIN=13be44c31a98c1f05114663ad0de60ac49f73d2182f76a8327e269364d9276e9
set -- "$DATA" "$LAB/verified-full/train" "$LAB/lines47" "$OUT"
"$PY" -B eval/hand_page67.py "$@"
"$PY" -B eval/hand_page67.py "$@" --verify "$PIN"
```

The first command after setting the arguments creates the private stage
atomically. The second fully rebuilds it in memory and checks every byte.
For a sealed-stage check alone, `hand_page67.verify(out, pin)` validates
the exact owner-only inventory and returns the private references without
reopening sources. Pass a `Path` and the trusted receipt digest.

| Input or artifact | SHA-256 |
| --- | --- |
| Original 47 receipt | `e4d31d740fd1c23366b01b39245df986ec5257c6aa677435046474af6a8b32df` |
| Sorted page allowlist | `3692b5b2301a76e5d8294d87a26775730ea8db5644e50e4d2ece6d19efdd8224` |
| Source pairs | `1fb2b9e2da09b69eba28a5c0f95190654d56a32ece8c71dcb7d9abae90610d92` |
| Stage script | `455247a4fc186afdc97e0cccfa5e87a547f0de85bc211db1a97d5d74358d895f` |
| Blind manifest | `67c6ad9da67bd7e0bef681138b4080b4f01127fc05e191b85e8c50d40c6c1ef2` |
| Private references | `1e2ad82d32d8f4e9534b2a443d301db9545455173ca62e336f46c476cedb30bf` |
| Stage receipt | `13be44c31a98c1f05114663ad0de60ac49f73d2182f76a8327e269364d9276e9` |

The two aggregate source pins use compact JSON arrays without a trailing
newline. The source pairs are lowercase hex digests of [scan, annotation]
in the same lexicographic order as the private page allowlist.
