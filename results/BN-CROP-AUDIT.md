# BN-HTRd source-page audit · 17 December 2026

**Quarantine 72 training lines and 109 validation lines in the supplied
archive.** Sixteen training images came from a reserved page. Exclude the
corresponding 19 word samples from any claim about unseen pages for the
published v1 model or its descendants. The 955 scored **line** images
came from 71 other pages. All 71 were disjoint from the physical training
and validation pages. Writers can still overlap.

## How the defect was found

The [first mixed adapter](OCR-ADAPTER-TRIALS.md) returned empty text on
13 of the 608 historical validation lines. Every one came from writer
folder 9. These inputs were 10–21 pixels high, including one 2-pixel-wide
sliver. Inspection found nearly blank strips and fragments of letters.
A crop filename and a disjoint list of page IDs had given a false assurance
of separation.

The [pixel audit](../finetune/bn_integrity.py) reconstructed all 13,571 line
images from the public [BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4)
scans by Md Ataur Rahman et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
For each line, apply the normalized box in its named page's annotation
file to every candidate scan in the same writer folder. Multiply both
endpoints by that scan's dimensions and truncate to integers. Decode in
color with OpenCV, crop, encode to JPEG at the default quality and compare
SHA-256 to the original crop. Each line matched exactly one page. For the
955 benchmark lines the extra Pillow RGB JPEG encoding at quality 95
also reproduced the images in the scoring set byte for byte.

| Split | Declared pages | Actual source pages | Shifted lines | On a reserved page |
| --- | --- | --- | ---: | ---: |
| Training | `65_1`, `65_2` | `65_2`, `65_3` | 56 | 0 |
| Training | `121_1` | `121_2` | 16 | 16 |
| Validation | `9_1` through `9_5` | `9_2` through `9_6` | 109 | 0 |
| Test lines | 71 | Same 71 | 0 | 955 |

All eight shifted pages use the next scan's pixels under the original
box coordinates and text. All three affected folders have a first page
with a `.jpeg` or `.png` extension. This is consistent with an exporter
skipping the first scan. The original exporter was unavailable for review.
The audit cannot verify every transcript or identify similar photographs
saved under other names.

An independent reconstruction agreed on all 13,571 lines and found no
byte-identical or decoded grayscale duplicate across the 760 physical
pages. Of the 75 reserved IDs, four contribute no scored lines. Page
`121_2` contributes 19 word samples. The full page is compromised for
word evaluation regardless of the amount of ink in a particular crop.
This finding concerns the supplied training data. There is no proof of
the exact examples consumed by every historical release.

## Consequences

* The first mixed experiment at `fdbd5cd` sampled seven shifted training
  lines, including four from the reserved page. Its 608 validation
  examples included the 109 shifted crops. The BPS-only experiment did
  not add BN lines. Both inherited the published v1 starting point.
* On the original 608 validation predictions, restricting the comparison
  after the audit to the same 499 verified lines gives 490 grapheme
  edits for v1, 3,404 for the BPS specialist and 528 for the first mixed
  adapter out of 11,850 graphemes. All three have zero empty responses on
  those lines. This is a retrospective slice with four writer folders.
* The separate [five-page replay](BN-WRITER9-SENSITIVITY.md) used the
  intended source scans. All 13 empty answers disappeared. Geometry,
  repeated text and ordering matter alongside recognition. This diagnostic
  leaves all original files and scores unchanged.
* Keep the existing published checkpoint as the operational rollback
  target. Rebuilding manifests cannot remove prior exposure from weights.
  The printed-parent comparison starts without the Comptech handwriting
  fine-tune. The printed parent's upstream training inventory is unknown.

## Reproduction and guard

Use private storage and a fresh output directory. The run used Python
3.12, OpenCV 5.1.0, NumPy 2.5.5, Pillow 13.0.0 and openpyxl 3.1.5.
The audit deliberately compares alternate scans, including held pages.
The training path verifies **only the named training or validation scan**.
No test image, text or geometry is needed in the training container.

```sh
umask 077
python3 -B finetune/bn_integrity.py "$DATA_ROOT" --include-test
python3 -B -m unittest discover -s finetune
python3 -B finetune/build_bnht_rd_sft.py --root "$DATA_ROOT/BN-HTRd/Dataset" \
  --out "$NEW_DATA/finetune" --copy-images
```

The builder retains the historical train/validation assignments, filters
the eight source IDs and verifies the retained lines before writing the
manifests. It needs openpyxl because the active sheet can differ from
sheet one. An XML-only build missed 97 writer-17 lines and changed six
other labels. With the declared dependency installed, the fresh build
reproduced all retained manifest records in their original order.

| Verified partition | Lines | Pages | Writer folders | ERNIE manifest SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Training | 11,936 | 652 | 135 | `3514a14085e119e7e218bbd26ab98069b6039fbf189422a33956b8fade0818b8` |
| Validation | 499 | 29 | 4 | `90c0ff88da90462b02ad22731ac5eb860e36fc2aa1de4ffe0c43043c91f1f4da` |

The [adapter preparation](../finetune/ocr_adapter/README.md) accepts
the two original manifests together or the two rebuilt ones together.
It filters the same IDs and checks each selected BN crop. The training
runner pins the resulting manifests, including image hashes.

The legacy v2 assemblers filter the known shifted IDs by metadata,
including 18 existing faint derivatives. They do not establish a fresh
pixel match for an augmented image. Rebuilding the faint set in new
storage produced 2,500 derivatives. Reusing an existing directory fails.
The updated builder, staging commands, and assemblers ran on isolated
copies. No archived input or historical result was overwritten.
