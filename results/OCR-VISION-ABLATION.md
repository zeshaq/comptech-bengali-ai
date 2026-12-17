# What the text and visual updates contribute

**Keeping both branches gave the most exact handwriting readings.** Relative
to the printed parent, the joint adapter gained 62 exact BN-HTRd lines
and lost 18. On the BPS composites it gained 176 and lost none. On the
128 printed lines it lost six and gained none. The text branch alone
already suppressed every false reading on the 96 paper controls.

This 17 December 2026 [development diagnostic](../finetune/ocr_adapter/VISION-ABLATION.md)
switches parts of one [jointly trained adapter](OCR-VISION-TRAINING.md)
on and off at inference. **Text** keeps the joint update to all 18 language
attention blocks. **Visual** keeps the update to the last four visual
attention blocks. **None** restores every original projection. **Full**
keeps both updates. The separately trained text adapter in the training
study is a different experiment.

## Exact readings and omissions

Every correct response must finish uncapped. Handwriting uses the existing
punctuation and spacing normalization. Printed comparisons use NFC, spacing
and danda normalization. The last column is the change in the visual
branch's contribution when text is enabled, in counts, computed as
`(full − text) − (visual − none)`.

| Outcome | None | Text | Visual | Full | Interaction |
| --- | ---: | ---: | ---: | ---: | ---: |
| BN exact / 499 | 137 | 136 | 163 | 181 | +19 |
| BN without identical rehearsal wording / 445 | 113 | 109 | 137 | 149 | +16 |
| BPS exact / 401 | 25 | 130 | 53 | 201 | +43 |
| Printed exact / 128 | 113 | 108 | 111 | 107 | +1 |
| Paper correctly empty / 96 | 0 | 96 | 0 | 96 | 0 |
| Field blank correctly empty / 48 | 8 | 41 | 8 | 40 | −1 |
| Normal field exact / 48 | 42 | 47 | 43 | 45 | −3 |
| Faint field exact / 48 | 37 | 42 | 41 | 41 | −5 |
| Small field exact / 48 | 38 | 36 | 38 | 36 | 0 |
| All four field views correct / 48 | 7 | 31 | 7 | 30 | −1 |

The 445-line row is a subset of BN. The four views share each underlying
field. Text and full omitted the same four nonblank small fields. Their
96 correct paper abstentions were all immediate end-of-sequence responses.

On 19 BN and 68 BPS lines, full was the only setting with an exact
answer. The interaction also includes reversals. On 345 digit-bearing BPS lines, the four arms in
table order preserved the ordered digit values on 80, 191, 132 and 261.
Full dropped exactly the initial zero on one of 30 leading-zero sequences.
On print, full changed digit values on 20 lines, up from 14 with none.
Digit tests ignore other characters.

## Paired checks and error concentration

Gains / losses compare the second arm to the first on the same inputs.
Raw changes count altered untrimmed responses across all 1,316 inputs.

| Comparison | Raw changes | BN | BPS | Print | All four field views |
| --- | ---: | ---: | ---: | ---: | ---: |
| None → text | 1,009 | 29 / 30 | 106 / 1 | 0 / 5 | 25 / 1 |
| None → visual | 727 | 47 / 21 | 31 / 3 | 0 / 2 | 0 / 0 |
| None → full | 1,007 | 62 / 18 | 176 / 0 | 0 / 6 | 23 / 0 |
| Text → visual | 987 | 54 / 27 | 9 / 86 | 3 / 0 | 1 / 25 |
| Text → full | 587 | 57 / 12 | 76 / 5 | 1 / 2 | 1 / 2 |
| Visual → full | 959 | 42 / 24 | 149 / 1 | 0 / 4 | 23 / 0 |

| Grapheme edits, including capped readings | None | Text | Visual | Full |
| --- | ---: | ---: | ---: | ---: |
| BN / 11,850 | 2,260 | 2,427 | 1,611 | 1,498 |
| BPS / 6,591 | 3,520 | 1,226 | 3,117 | 439 |
| Print / 2,596 | 17 | 46 | 23 | 41 |
| Nonblank short fields / 306 | 65 | 279 | 46 | 287 |

One of four BN folders accounts for 528 of the 762 fewer edits with full
versus none. On BPS, 2,000 paired resamples of 41 sheets give a descriptive
95% interval of −53.246 to −40.888 percentage points for that change in
grapheme error rate. Visual versus none spans −15.329 to +5.608 points.
BPS composites share the training construction process.

Caps totaled 15, 2, 27 and 2 respectively. Paper accounted for 15 in none
and 24 in visual. Three capped BPS outputs contributed 762 edits in visual,
and one contributed 250 in text. Text and full hit the same small-field
cap, adding 255 edits each. Full also capped on one matched blank.

## Verification

The [runner](../finetune/ocr_adapter/vision_ablation.py) merged once per
fresh process and restored inactive BF16 matrices. All 20 runs agreed
on every original and merged hash for the 72 text and 16 visual projections.
The recorded final hashes verified 880 restores and 880 retained updates.
The 10 none/full prediction files matched their historical SHA-256s.
Four historical parent runs used another L40S. All fresh runs used the
same L40S, BF16, SDPA, greedy `OCR:`, batch eight and a 256-token limit.

The [CPU scorer](../finetune/ocr_adapter/score_vision_ablation.py) reproduced
the aggregate file byte for byte. An independent audit checked the tensor
inventory, 664 measured batches, 5,264 predictions and paired counts.
These checks use recorded hashes. They do not recompute the merge from
private weights. This single-adapter development study cannot establish
transfer to new writers or support a Reader or Gateway release.

| Artifact | SHA-256 |
| --- | --- |
| Joint adapter | `fd517ae9645b6ad899aebee740811ad5936228823f6391e6f8655287cab534fe` |
| Tensor inventory lock | `3b7f04c11f73c401c007854faa2788aac48b8221a60b38bffc0f49a2b70f704c` |
| Aggregate report | `8a9dd29dec2a8f24a721651548918793fd0dd3bbfcc759e50a4e1e40fb494e39` |
