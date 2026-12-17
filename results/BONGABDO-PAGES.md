# Bengali handwriting on 111 full-page scans

**Keep v1 as the historical handwriting control.** On the same real
pages the earlier mixed adapter made slightly fewer grapheme edits but
81 more word edits than v1 with either layout method. No page matched its
reference exactly. Even the lowest grapheme error rate was **32.48%**.
Do not extrapolate the much lower error rates on already cropped BN-HTRd
lines to full documents.

## Protocol

The [frozen page protocol](../scan-service/eval/BONGABDO.md) uses all
111 scans from Ayanabha Ghosh's [Bongabdo release](https://archive.ics.uci.edu/dataset/894/bongabdo)
(UCI, 2023, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The 223 local files matched the published archive by name and SHA-256.
There are 49 distinct writer labels and 100 distinct normalized
transcripts. Retain every page, including repeated wording.

The v3 and v5 line detectors ran separately. Their outputs contained
1,664 crops (1–34 per page) and 1,708 crops (1–35 per page) respectively,
with 1,620 shared byte for byte. Eighty pages had identical ordered crop
lists. Each model saw the **same 1,752 distinct anonymous PNGs** and
reused predictions on repeated appearances. Transcripts and identities
remained local. Each page was reconstructed in the detected order using
one separating space and [the original normalization](../eval/gcer.py).
This includes errors from segmentation, recognition, reading order and
reference mismatch. It does not identify which stage caused a given edit.

The [historical mixed adapter](OCR-ADAPTER-TRIALS.md) and stock v1
were specified before scoring. The mixed run inherits prior supervision
and has both [BN crop](BN-CROP-AUDIT.md) and [BPS glyph](BPS-GLYPH-AUDIT.md)
issues. Both arms use v1 at `89dff80b34cb7c70e914d75deb67d3ab414a3c02`.
The mixed adapter SHA-256 is
`c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1`.
Keep these references and outputs out of model, prompt and checkpoint
selection. The [staging script](../scan-service/eval/bongabdo.py) was
frozen at `34b1dea`, inference at `54b838e` and scoring at `6fefa54`.

## Error counts

All rates pool edit counts over 105,615 code points, 67,844 graphemes
and 16,792 words. No page was empty. The three unique empty crops from
the mixed model contained only EOS. The two views of a given model
share any prediction on identical crops.

| Model | Layout | Code point edits (%) | Grapheme edits (%) | Word edits (%) | Empty crops | Capped crops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v1 | v3 | 34,160 (32.344) | 22,887 (33.735) | 8,246 (49.107) | 0 | 0 |
| v1 | v5 | 33,287 (31.517) | 22,324 (32.905) | 8,141 (48.481) | 0 | 0 |
| Mixed | v3 | 33,835 (32.036) | 22,632 (33.359) | 8,327 (49.589) | 2 | 1 |
| Mixed | v5 | 32,910 (31.160) | 22,036 (32.480) | 8,222 (48.964) | 3 | 1 |

## Paired differences

The following changes are in **percentage points of grapheme error**.
Negative values mean fewer errors. The descriptive percentile intervals
use 2,000 joint resamples of writer labels, seed 1217. The page columns
count lower, equal and higher edit totals for the first named condition.
They were added after the aggregate comparison, along with the capped
page contribution. An independent implementation verified both counts
and intervals.

| Difference | Change | 95% interval | Better / tied / worse pages |
| --- | ---: | ---: | ---: |
| Mixed minus v1 with v3 | −0.376 | −1.020 to +0.148 | 59 / 5 / 47 |
| Mixed minus v1 with v5 | −0.425 | −1.064 to +0.103 | 58 / 5 / 48 |
| v5 minus v3 with v1 | −0.830 | −1.569 to −0.191 | 20 / 80 / 11 |
| v5 minus v3 with mixed | −0.878 | −1.614 to −0.235 | 20 / 80 / 11 |

The single page with a capped mixed answer contributed 141 of the
255 fewer grapheme edits with v3 and 130 of 288 with v5. This page remains
in all totals. The cap by itself cannot explain the page difference.
The model comparison is inconclusive. The v5 gain is more consistent,
but 11 pages regressed. The [grid and scribble checks](OCR-LAYOUT-AND-LOAD.md)
also show extra detections. Keep v5 opt-in.

## Runtime

Both runs used a fresh offline process on the same L40S, RGB images,
ordinary cache, `OCR:`, BF16 greedy, batch eight and a 256-token cap.
The [lab procedure](../docs/OCR-BENCH.md) times 219 batches per run
after warmup. There is no per-layout speed comparison because each run
saw the union of both crop lists.

| Model | Seconds | Crops/s | Batch p95 seconds | Generated tokens | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 143.47 | 12.21 | 1.051 | 50,430 | 3,365 / 5,906 |
| Mixed | 146.17 | 11.99 | 1.112 | 50,945 | 3,364 / 5,958 |

These times exclude page detection, queueing and application transport.
No deployment or application routing changed. Discard the inference
process to restore the original model.
