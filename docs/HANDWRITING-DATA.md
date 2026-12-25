# Handwriting source inventory

This guide covers six of the ten local collections. See the
[document inventory](DOCUMENT-FACTORY.md#what-we-already-have) for the other four. Count the images once even if both an archive and extracted
directory exist. The project data directory also has BN-HTRd. Use private
storage for staging. Do not put original images, transcripts, contributor
identifiers or predicted readings in Git.

## What the 17 December 2026 experiments used

| Collection | Verification and use |
| --- | --- |
| [BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) | CC BY 4.0. The 24,398 raw JPEGs, 24,398 processed PNGs and report matched the project copy by path and SHA-256. The renderer uses the raw images. Follow the [sheet exclusions](../results/BPS-GLYPH-AUDIT.md) before training on composites. |
| [BanglaLekha-Isolated v2](https://data.mendeley.com/datasets/hf6sf8zrkc/2) | CC BY 4.0. Of 166,105 local PNGs, only the ten numeral classes were inventoried. The [first study](../results/BANGLALEKHA-NUMERALS.md) used 800 forms. The [transfer check](../results/BANGLALEKHA-TRANSFER.md) reserves another 500 disjoint forms. The [field benchmark](../results/HAND-NUMBER-PROTOCOL.md) reserves a further 570. All are scoring only. Filenames contain personal attributes. Use opaque IDs and keep the spreadsheet out of the study. |
| [Bongabdo](https://archive.ics.uci.edu/dataset/894/bongabdo) | CC BY 4.0. All 111 scans, 111 transcripts and the metadata file matched the UCI release. Keep this [page transfer check](../scan-service/eval/BONGABDO.md) independent of training and model selection. The [learned layout](../results/BONG76.md) and [crop margins](../results/MARGINS88.md) use the same scans. Only anonymous crops reach the GPU job. |
| [BN-HTRd v4](https://data.mendeley.com/datasets/743k6dm543/4) | CC BY 4.0. This project source is separate from the six Desktop collections. Use the [physical page checks](../results/BN-CROP-AUDIT.md) for line training and validation. A held page does not imply a held author or unseen wording. Reserve [seven unused pages](../results/BN-UNUSED-PAGES.md) in two folders for a separate diagnostic. |

The [historical document lines](../results/HISTORICAL-LINES.md) come
from existing project fixtures. Only the workstation CPU comparison
uses them. Keep their images, references, per-sample hashes and raw
model readings on that machine and out of Git.

## Collections left out

* [BanglaWriting v1](https://data.mendeley.com/datasets/r43wkvdk4w/1)
  uses CC BY-NC 3.0. The 520 JPEGs and 520 JSON files match the project
  copy by content, despite different directory layouts. No examples were
  used in these experiments.
* [PromitoLipi v1](https://data.mendeley.com/datasets/fnw59h7y89/1)
  lists CC BY 4.0. The local inventory has 9,910 bitmaps and 9,830 XML
  files. Numeric bounding boxes alone cannot serve as Unicode references.
  The publisher attributes about 30% of the words to CMATERdb sources.
  Confirm the class mapping and provenance before deriving labels.
* [Dolil v1](https://data.mendeley.com/datasets/yk3c3xy9vm/1) describes
  653 handwritten land-record images under CC BY 4.0. There are 653
  local JPEGs and no local transcript files. A matching count cannot
  authenticate the images. Treat them as sensitive and exclude them
  from training and scoring without independent provenance and review.

Personal documents and other downloads outside these named collections
were excluded. Information about a hosted release does not verify a
local copy. Keep the publisher's attribution and any applicable notices
with each derived dataset. A dataset licence does not authorize serving
a particular model through [AI Gateway](MODEL-OPERATIONS.md).
