# Handwriting transfer to the 111 Bongabdo scans

## Question fixed before predicting boxes

On a different collection of full pages, what happens to the pooled
grapheme error rate (GER) of the same handwriting reader when the
[frozen row detector](DETECTOR74-CHOICE.md) supplies its crops in
place of v5? Use the three **Both** fits at seeds 1217–1219, logical
order and the fixed training-only character prior from [the internal
study](../../results/HAND67.md). Use a paired difference in percentage
points, learned minus v5. Report both directions of change and the
descriptive interval even if the layout fails to transfer.

Use v3, the same ensemble without the prior, and stock handwriting v1
as secondary controls. In particular check whether a change in crop
layout affects both readers in the same direction. No thresholds, data
choices, model choices or text corrections follow from this diagnostic.
Prior v1 results on these pages are known. They are permanently excluded
from model selection, tuning and acceptance. A stock model's pretraining
overlap is unknown.

## Procedure

* Use all of Ayanabha Ghosh's [Bongabdo, 2023](https://archive.ics.uci.edu/dataset/894/bongabdo),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Verify the [existing corpus and layout hashes](../../scan-service/eval/BONGABDO.md).
  Stage only the full-resolution color pixels needed locally and the same
  two derived grayscale channels as for detector training. Check ordering
  against the sorted image stems. Use no transcript or writer label for
  inference. Never transfer full pages, source names, metadata or links
  between a crop and its page to the lab.
* Verify the six training receipts and replay development selection
  `f22390b5fbbe971b14952767cdc0f5e20bca3e04b3ecf2af538905b7f852041c`.
  Use the same 12-page batches including a short tail, combined raw
  outputs and nearest peaks at 0.36. Keep the predicted half-open
  rectangles in order without additional padding, clipping or rotation.
  Encode each extracted color region as PNG. Retain both historical
  layouts exactly. Replay the full input build before observation.
* For the recurrent models, convert every region from BGR to grayscale
  with OpenCV, then use the same height 48, padding, LANCZOS resizing and
  width buckets as for the internal pages. Observe the union of unique
  padded arrays in ascending pixel digest order per width. Store a slot
  per occurrence. Unsupported widths count as empty readings, including
  repeated occurrences. Raise only the offline observer's inventory limit
  from 2,500 to 5,000. Keep batch 32, FP32 without TF32, all frames,
  state hashes, alphabet, logical markers and decoding settings fixed.
  Check all raw paths by replay before scoring.
* Reuse v1's authenticated predictions from the [seven-way comparison](../../results/BONGABDO-SEVEN.md)
  for every identical PNG. Run only new unique PNGs, first occurrence
  order, same pinned v1 and observer, BF16 greedy `OCR:`, dynamic cache,
  batch eight, 256 tokens. This preserves the historical control. Neighboring
  crops in the new batches can differ from the old ones. Treat changes as
  a comparison of pipelines, since batch shape can affect v1's answers.
  Do not fit or select an adapter.
* Use the separate private workstation for scoring after sealing the
  readings. Join all occurrences with a space, including empty, repeated
  and capped readings. Apply only the same page normalization and scoring
  as in the earlier comparison. Include even pages with no boxes. Require
  exact replication of v1's v3 and v5 totals. Report errors over all
  105,615 code points, 67,844 graphemes and 16,792 whitespace-delimited
  words, exact and empty pages, unsupported, empty and capped crops and
  pages affected. Pair by page and resample the 49 writer labels in
  2,000 draws with the original procedure. The labels need not be unique
  writers. There are no reference regions for measuring geometric misses.
* Retain all files with images, weights, references, text or per-page
  information privately outside Git. Share aggregate measurements and
  procedure digests only. Neither a serving change nor an application
  integration trial is part of this study. Revert by keeping the old
  readers and v3/v5 inputs. Discard the isolated processes.
