# Handwritten line margin data · study 79

This workstation-only stage reconstructs the **414 fit pages** from
[study 74](DETECTOR74.md). It supplies the original-resolution ink, the
two detector channels and a numeric link to each available study 47 fit
slot. It runs no detector or reader. All individual hashes, ledgers,
scans and derivatives stay private, outside Git. Handwriting can remain
identifiable after removing the filenames.

[BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) by Md Ataur Rahman
et al. is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We selected training pages, converted them to grayscale PNGs, reproduced
the two downsampled channels and integer rectangles, and linked supplied
numeric annotation ordinals to archived training slots. Keep this credit
and change history with the derivatives.

## Fixed scope and checks

| Folder rank from 74 | Role in 79 | Folders | Pages | Rectangles | Linked | Unlinked |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 41–60 | Inner holdback | 20 | 80 | 1,410 | 1,405 | 5 |
| 61–126 | Training | 66 | 334 | 6,046 | 6,019 | 27 |
| **Total** | | **86** | **414** | **7,456** | **7,424** | **32** |

The holdback applies only to the new fit. The study 74 detector used
all 414 pages and the study 47 reader used their linked line images.
Comparisons here measure internal development effects. Folder ranks
are writer proxies. They cannot establish independence of writers,
unseen text or transfer to new documents.

1. [Reconstruct](../../eval/hand_fit79.py) the pinned study 47 training
   roster with the [74 metadata checks](DETECTOR74-DATA.md), discarding
   the reference suffix before parsing. Remove the eight diagnostic
   folders, reserved pages and both sides of known page shifts as in 74.
   Select exactly ranks 41–126 and pin their sorted allowlist, numeric
   slots and crop digests. The image and target arrays from 47 stay closed.
2. Authenticate the existing study 74 receipt and hash both complete
   streams. Read only the literal `folder_group` field by regex before
   parsing a ledger row. Seek directly to selected offsets after hashing
   the opaque NPY. Require all selected canonical geometry lines and
   the resulting C-order array to match their aggregate pins. The old
   full-rank verifier and source loader are never invoked.
3. Probe only exact allowlisted source basenames and their numeric line
   annotations. Pin the ordered scan and annotation digest pairs before
   decoding. Retain original annotation order and integer half-open
   rectangles, using `int((cx ± w/2) * width)` and the analogous
   vertical expression. Require nonempty in-bounds distinct rectangles
   and keep every ordinal, including those without a JPEG.
4. Decode the original BGR raster with OpenCV. At each linked ordinal,
   require default JPEG re-encoding of the BGR crop to match the archived
   bytes exactly. Check the width bucket and unique zero-based slot.
   Convert the full page with `COLOR_BGR2GRAY`, run the unchanged
   [feature function](../../eval/hand_fit74.py) and compare both planes
   and the four original geometry fields byte for byte. Encode a
   metadata-free grayscale PNG and verify a lossless pixel round trip.

All 7,424 JPEG checks passed. The 89 slight fractional boundary
overruns all projected in bounds without clipping. One scan had
undefined EXIF orientation 0. Its BGR pixels matched OpenCV decoding
with orientation handling disabled.

Of 397 fully linked pages, 75 were in the inner holdback and 322 in
training. Two holdback and 19 training ordinals were missing before
a later link on the same page. The remaining 3 and 8 missing ordinals
respectively were trailing. An independent stage-only check used
Pillow to verify the 414 PNGs and recomputed the geometry, image
inventory, cue and numeric link digests without importing the builder.
A further check compared the full grayscale planes returned by Pillow and
`gray(root, record)`. Every pixel agreed on all 414 pages. A second
reconstruction from source reproduced every staged byte, including
the receipt.

## Interface and reproduction

`verify(root, pin)` checks the sealed inventory and returns `(cues, records)`.
Rows follow ascending raw cue SHA-256. Pass paths as `pathlib.Path` objects.

| Artifact | Contract |
| --- | --- |
| `cues.npy` | C-order `uint8` of shape `(414, 2, 768, 128)`. |
| `geometry.jsonl` | `width`, `height`, `folder_group`, `boxes`, `links`, `image_sha256`. Use `geometry(record)` for the four original fields. |
| `pages/<image_sha256>.png` | One original-sized 8-bit plane. Use `gray(root, record)` to verify and decode it. |
| `summary.json` | Source and output digests, software versions, counts and attribution. |

`boxes[j]` is the original `[left, top, right, bottom]` rectangle in pixels
for one-based ordinal `j+1`. Its corresponding `links[j]` is either
`[bucket, slot]` in the study 47 fit partition or `null`. Missing links
carry no transcription or blank claim. Never compress the list of links
before aligning it to the annotations. The PNG captures original page ink.
It has no extra JPEG compression from the archived patch encoder.

Use Python 3.12.3, Pillow 10.2.0, NumPy 2.5.5 and OpenCV 5.1.0 with one
OpenCV thread and OpenCL disabled. Set `PY` to the pinned interpreter,
`LAB` to the owner-only lab, `DATA` to the approved source root and
`OUT` to a fresh sibling stage. The last command repeats the source
reconstruction and checks every output byte against the sealed stage.

```sh
umask 077
export PYTHONPATH=/usr/lib/python3/dist-packages
"$PY" -B -m unittest discover -s eval -p test_hand_fit79.py
set -- "$DATA" "$LAB/verified-full/train" "$LAB/lines47" "$LAB/hand-fit74" "$OUT"
PIN=$("$PY" -B eval/hand_fit79.py stage "$@") || exit 1
test "$PIN" = 8a0c19a7127e310f587ec285f6039f4c07fe6e88616066ab62a00415a72b7e02 || exit 1
"$PY" -B eval/hand_fit79.py verify "$OUT" "$PIN" || exit 1
"$PY" -B eval/hand_fit79.py replay "$@" "$PIN"
```

| Aggregate | SHA-256 |
| --- | --- |
| Original 74 receipt | `e43ee98c1f09b8e190f5a718b08563cccc72ed8e90dd047532b536860a7e6c73` |
| Restricted allowlist | `e181bc06561008635462d10c949bd3a68e6ae71caac75c392fff1088de4a7072` |
| Ordered scan and annotation pairs | `cf962c7b7d0929d133d6d214332ed0ad5645a68c1296ed73f36541c963efe123` |
| Numeric links by group and ordinal | `cc48716e36192c9f2e60a3737d3f7747dae681ee5f8911826f7a101827e11fe6` |
| Original four-key geometry subset | `216bb341a0d737abbeb43c31f5a5cb139a7f72d751d53b732187815285b3e4a6` |
| Feature array | `0770275615a3650c32f087be91b68ee45527613b4c3dda918d37c9f1102584af` |
| Ordered PNG hash list | `fcf6df905b8f515ed83dc23113e1b6f9fbb7e0b8885982294b69d8ba1678e7b4` |
| Linked ledger | `1569129a3b58cecd2b71702a2d0a4d157d97af8b2bccd05bfc84b44a3683f3d4` |
| Script | `c3001f54981b67906a855cb5249c278c3760bc9fed3a1b2ac3449c6b8a9f1557` |
| Receipt | `8a0c19a7127e310f587ec285f6039f4c07fe6e88616066ab62a00415a72b7e02` |

The PNG digest covers the compact JSON array of lowercase PNG SHA-256
strings in cue order, without a trailing newline. The numeric link digest
uses sorted `[group, [[ordinal, bucket, slot], ...]]` entries with one
entry per page, in the same compact encoding.
