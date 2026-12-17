# Wide identifiers beside genuine word spaces

**Practicing both digit spacings improved exact placed words from
41,642 to 42,176 of 44,544.** The paired gain was 1.20 percentage points
with a 95% interval of 0.56 to 1.83. The boundary model joined eight
of 512 genuine pairs, down from 55. It also created three new joins.
Complete pages increased by 76, with uncertainty extending to a loss.
Keep ordinary boundaries on unmarked lines. Provide separate evidence
about whether a field contains one code before forcing a single read.

## Matched comparison

The [training design](../finetune/printed_words/TRACKING.md) changes
spacing practice alone. Both models received 63,370 prior views and
8,192 supplementary views per epoch. Compact repeated the first two
layouts. Expanded also saw wider gaps inside each code. The central
gap of a compact pair was as wide as an internal gap of a tracked
single. On 39 training pairs the center candidate had identical local
mask and geometry with opposite targets. Context outside that local
window can matter.

The [development study](PRINT-TRACKING-PROTOCOL.md) uses 256 invented
sources. Each supplies four versions of one target, three ordinary
lines and one negative band. On a page the four positive bands and
negative band are provided as separate crops. Each ordinary line and
negative occurs on four pages, each target once. One reading per
distinct input was reused for each model. Three fixed mixed-script
readers shared the same geometry. All metrics include missing regions
and every legitimate empty reading. Only training arrays supplied
supervision. No development field boundary informed the fits.

A correct placed word requires a one-to-one box match at IoU ≥ 0.5
and NFC exact spelling. The matching ignores text. Complete pages
require every line correct and in order, without extra words or blank
emissions. Literal and normalized placed counts agreed for both fits.
Only Expanded against Compact is the primary comparison.

| Cuts | Correct placements / 44,544 | Missed | Located but wrong | Extras | Distinct word reads correct / 21,504 | Complete pages / 3,072 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 17,895 | 25,029 | 1,620 | 7,638 | 8,727 | 0 |
| Parent with robust foreground | 35,835 | 5,544 | 3,165 | 5,970 | 17,508 | 0 |
| Relative spacing | 35,790 | 5,604 | 3,150 | 6,153 | 17,463 | 0 |
| Compact | 41,642 | 1,194 | 1,708 | 2,871 | 20,408 | 1,301 |
| Expanded | 42,176 | 825 | 1,543 | 2,682 | 20,816 | 1,377 |

| Reader | Placements, Compact → Expanded / 14,848 | Pages / 1,024 | Isolated exact singles / 512 | Both codes exact / 512 |
| --- | ---: | ---: | ---: | ---: |
| 1217 | 13,877 → 14,055 | 433 → 459 | 476 → 489 | 451 → 504 |
| 1218 | 13,885 → 14,063 | 436 → 461 | 484 → 497 | 451 → 504 |
| 1219 | 13,880 → 14,058 | 432 → 457 | 483 → 496 | 451 → 504 |

Across placements the change gained 1,068 and lost 534. Across sources
77 improved, 35 worsened and 144 had no net change. There were 309
page gains and 233 losses. The following intervals use 2,000 paired
draws of complete source groups with all variants, repeats and readers
kept together. They describe this development generator.

| Outcome | Compact | Expanded | Total | Change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Complete pages | 1,301 | 1,377 | 3,072 | +2.47 [−2.38, +7.13] |
| Correct distinct word reads | 20,408 | 20,816 | 21,504 | +1.90 [+1.31, +2.47] |
| All target words | 13,330 | 13,696 | 13,824 | +2.65 [+1.89, +3.43] |
| Ordinary words | 7,078 | 7,120 | 7,680 | +0.55 [−0.31, +1.41] |
| Code words | 4,167 | 4,506 | 4,608 | +7.36 [+5.27, +9.51] |
| Codes starting with zero | 1,387 | 1,498 | 1,536 | +7.23 [+4.56, +10.08] |
| Exact isolated single | 1,443 | 1,482 | 1,536 | +2.54 [+1.17, +4.10] |
| Exact isolated pair | 1,353 | 1,512 | 1,536 | +10.35 [+7.42, +13.48] |

Correct code counts after converting both digit scripts to ASCII
were the same. Across 1,152 reads per pattern the changes were
1,047 → 1,137 for ASCII, 1,029 → 1,101 for Bengali, 1,050 → 1,140
for alternating scripts and 1,041 → 1,128 for two script blocks.

## What changed in the ink

Count each geometry once. A split touches a code's ink with several
regions. A join touches both codes with one region. A correct pair
requires a separate, isolated match for each. A pair can fail isolation
even when neither word is joined to the other.

| Cuts | Split compact single | Split tracked single | Joined compact pair | Joined tracked pair | Isolated pairs / 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 109 | 128 | 67 | 89 |
| Robust parent | 0 | 213 | 137 | 3 | 183 |
| Relative | 0 | 226 | 137 | 3 | 182 |
| Compact | 6 | 8 | 12 | 43 | 451 |
| Expanded | 4 | 1 | 6 | 2 | 504 |

Each of the first four columns has 256 opportunities. Expanded removed
11 splits and introduced two. It removed 50 joins and introduced three
on previously exact pairs. The original foreground fired on all 128
ruled negatives, while all methods using robust foreground left every
ruled negative empty. All methods left all 128 plain negatives empty.
Both fitted heads treated all 32 **visually ambiguous** controls as one
code. No intent receives credit on those images.

The [paired join diagnostic](../eval/printed_join_diagnostic.py)
verified that all eight Expanded joins yielded the exact concatenation
of the two source codes with a raw score of at least 0.99, for all
three readers (24 of 24). That includes all nine readings of the three
newly joined pairs. Those readings remain incorrect. A score for the
characters in one region cannot certify that it should be one region.
The [ordinary-spacing follow-up](PRINT-SPACING59-RESULTS.md) retains
the combined diagnostic digest.

The [prespecified sensitivity check](../finetune/printed_words/TRACKING.md#fit-and-sensitivity-check-before-development-recognition)
removed 11 groups with possible older zero-padded equivalents of a half
code. Exact placements went from 39,863 to 40,373 of 42,630, a gain of
1.196 points [0.542, 1.872]. Removing two such ambiguity controls left
30 single decisions for both heads. There were also 122 possible
half-code aliases among training sources. Neither half nor whole
numeric families overlap between the two new stages.

## Ordinary lines and score changes

A [separate analysis](../eval/print_tracking_ordinary.py) compared
existing predictions with reference text and required boxes at the true
spaces. Expanded got 620 of 768 ordinary partitions
right. It changed 86 relative to Compact, with 37 newly exact and 27
newly broken. The 161 extra cuts were all inside 6,008 candidate gaps
in compounds. None occurred in the 3,882 heading interiors. English
lines alone had 109 incorrect partitions out of 256. Exact English lines
across readers fell from 449 to 440 of 768. Bengali rose from 704 to
707 and mixed from 630 to 666.

Of 1,591 Expanded pages failing only on ordinary lines, 994 failed
only on English. On 1,233 of the 1,591, other observed partitions
supplied correct readings of every required ordinary rectangle. In
194 cases a required reading was wrong and in 164 it was missing or
disputed. This accounting gives **no additional credit**. It motivates
testing ordinary spacing directly.

Across all 21,117 identical boxes on distinct inputs no text changed,
but 1,819 raw scores changed. At a raw CTC score ≥ 0.99, Expanded still
had 3,842 erroneous placements among 45,429 emitted regions. A separate
audit attributed 2,578 to extras. Compact had 4,153 among 45,204.
Counting each input once
per reader, Expanded had 942 errors among 7,962 such ordinary regions
and 74 among 13,581 target regions. The score alone cannot establish
completeness or position.

## Cost and verification

Both fits used one offline L40S, seed 1217, 14 epochs, 3,920 updates,
1,246,285 valid candidates and 194,560 positives per epoch. Training
took 32.185 and 32.300 seconds and peaked at 2,428 MiB allocated and
3,442 MiB reserved. Inference processed all five methods together on
both panels in 18.765, 18.879 and 18.939 seconds by reader, including
CPU preparation inside the batches. Peak allocated and reserved memory
were 447 and 2,792 MiB. These are combined offline costs.

The [run verifier](../eval/print_tracking_study.py) at `0ce960f` binds
the reader, fitted heads, timings and complete outputs. The ordinary
analysis is at `91b46d3`. Independent reconstruction matched all 8,192
supplementary images, 174,148 gap masks, page geometry, 7,997 count
cells and 136 estimates. Replay locally with the pinned fonts and
environment in the protocol. All labels and observations remain private.

```sh
python3 -B eval/print_tracking_study.py "$LAB" | sha256sum
python3 -B eval/print_tracking_ordinary.py "$LAB" | sha256sum
```

| Private evidence | SHA-256 |
| --- | --- |
| Model lock | `398b011d3f949c2bb52c8bd5584c3de0ff4f00e92c5f890e5fb991f02db177d5` |
| Score | `49eec26ef15282e461ad40d1f1c0aebc1649198e4587952072127ac211ee8e6a` |
| Ordinary analysis | `48d9514bb623db5f4cdbc145c814d0f214122b686ae82a5626c08f637f787c7b` |
