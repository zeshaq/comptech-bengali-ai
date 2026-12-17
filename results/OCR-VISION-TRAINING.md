# Adapting the visual encoder for Bangla handwriting

**Adapting the last four visual attention blocks improved handwriting on the
printed parent.** On the full split, 181 of 499 lines were exact,
up from 146 with the text adapter alone. Gains concentrated in one
writer folder. The existing v1 control still read 311 lines exactly.
No checkpoint is proposed for replacement.

## Paired development runs · 17 December 2026

Use the [visual recipe](../finetune/ocr_adapter/README.md#adapting-visual-attention)
and [five-suite verifier](../finetune/ocr_adapter/study.py). The earlier
[text-only study](OCR-VERIFIED-TRAINING.md) used the base parent at
`1429249a4aff1455812af052e58701cf2462684c`. Both new trials use the
same parent, text-adapter initialization procedure, rows, order, labels,
512 blank controls, AdamW schedule, rank and two epochs. Neither uses
the short printed-field intervention. The visual arm updates the query,
key, value and output projections of the final four of 27 visual blocks,
raising trainable parameters from 2,506,752 to 3,096,576. The original
weights stay frozen.

Compare the final adapter from each run using BF16, ordinary cache,
SDPA, greedy generation, batch eight and the 256-token cap. Each arm
ran on an isolated L40S. The two arms used different cards of that type.
Small used 5,105 rows and 1,278 updates, full used 15,492 and 3,874.
The comparison uses one seed and one run per cell. The [gradient
diagnostic](OCR-INPUT-PREFETCH.md) limits causal claims from small
differences even with matching schedules.

| Split and adapter | BN exact / 499 | Edits / 11,850 | GER | Mean folder GER | Conjuncts / 919 | BPS exact / 401 | Edits / 6,591 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small text | 129 | 2,176 | 18.363% | 16.713% | 638 | 161 | 716 |
| Small text + vision | 136 | 2,019 | 17.038% | 15.422% | 645 | 190 | 566 |
| Full text | 146 | 1,857 | 15.671% | 14.189% | 665 | 164 | 736 |
| Full text + vision | 181 | 1,498 | 12.641% | 11.499% | 727 | 201 | 439 |

Of the 499 BN-HTRd lines, 445 have no identical normalized wording
in the full rehearsal pool. On those 10,750 graphemes, small went from
2,032 to 1,865 edits (100 to 109 exact). Full went from 1,737 to 1,404
(115 to 149 exact). A writer may share other wording. BPS is a synthetic
composite test and shares its construction process with training.

* Small gained 23 exact lines and lost 16. Its four changes in grapheme
  edits were −48, +5, −31 and −83. The paired 2,000-draw
  [writer bootstrap](../finetune/ocr_adapter/score.py) gave a descriptive
  95% interval of −2.234 to −0.407 percentage points for pooled GER.
* Full gained 50 exact lines and lost 15. Changes were −62, 0, −21
  and −276. One folder contributed 276 of 359 fewer edits. The interval
  was −6.457 to −0.351 points. With only four folders, neither interval
  estimates performance across new handwriting populations.

## Interference and cost

| Split and adapter | Printed exact / 128 | Edits / 2,596 | Changed digit values | Correct groups / 48 | Seconds | Images/s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small text | 105 | 59 | 20 | 33 | 307.86 | 33.16 | 10,540 / 23,246 |
| Small text + vision | 105 | 59 | 21 | 33 | 331.63 | 30.79 | 11,772 / 24,542 |
| Full text | 105 | 41 | 23 | 30 | 1,160.14 | 26.71 | 10,869 / 19,208 |
| Full text + vision | 107 | 41 | 20 | 30 | 1,280.06 | 24.21 | 12,622 / 21,082 |

Time covers both training epochs, validation and adapter writing after
initialization. The extra full run time was 120 seconds or 10.3%.
The stock printed parent had 113 exact lines and 17 edits. None of
the four adapters returned empty or capped answers on BN, BPS or the
printed lines. All abstained on the 96 separate paper controls.

Each [short-field group](OCR-FIELD-CONTRAST.md) includes a blank and
three printed variants. On full, correct blanks went from 41 to 40,
normal from 46 to 45, faint from 42 to 41 and small from 35 to 36.
Each arm reached the cap on one blank. The full visual run also hit
the cap on one small field. All outcomes count. The comparison leaves
mixed-script transcription and empty-field detection unresolved.

The verified visual adapter file hashes were
`3a43ca2fe1f80296c0c5df44f0858adf88e1427eae180ca96022ddd18d378891`
(small) and
`fd517ae9645b6ad899aebee740811ad5936228823f6391e6f8655287cab534fe`
(full). Keep these derivatives offline. Terminating the private process
discards the merge. No application or reservation depends on either.
