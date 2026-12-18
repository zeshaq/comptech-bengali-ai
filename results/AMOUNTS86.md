# Training a Bengali reader on amount punctuation

**Practicing complete amounts helped grouped values and hurt simpler
decimals.** Requiring both clean and compressed images to be correct,
Digits had 4,159 successes and Marks had 4,321 out of 4,608 attempts.
The gain was **3.52 percentage points** with a paired 95%
interval of **2.30 to 4.71**. All three seeds improved. The net change
came from 210 more grouped amounts and 48 fewer bare decimals.
The primary method **fails three safeguards**. It lost 22 digit-only
strings, four Bangla words and three English words on the same
two-capture measure. Keep the existing reader.

These results concern a single known field per image. The reader
merged every two-value control. Even the best amount rates leave
mistakes at high raw scores. No change to a product, model
release, review policy or Gateway follows from this comparison.

## Controlled fits and independent captures

The [protocol](../finetune/printed_words/AMOUNTS86.md) added the same
12,288 invented numeric sources to the same 73,728 rehearsal examples.
We fine-tuned the original printed syllable reader twelve times with
the cut model frozen. Digits used plain numbers. Marks printed those
numbers with decimals and, on half, Bangladeshi grouping and the taka
sign. JPEG repeated Digits with one JPEG round trip for half the new
inputs. Joint did the same for Marks. Compression quality was 52 or
82 in training. Batches and random draws were paired within seed.

The [first input recipe](../finetune/printed_words/AMOUNTS86-TRAIN.md)
failed a foreground preflight. It produced no fitted model. The
pre-fit amendment at `b431c2d` used the original ink estimator with
cuts suppressed for both training and observation. This occurred
before observing [study 83](CAPTURES83.md). A new 2,496-source
development panel used sizes, contrasts and JPEG quality 65 absent
from the supplemental training design. It shares rendering methods
and font families. Every source has two captures. Each of 1,536
numeric sources also has a separate digit-only rendering.

A hit requires the entire original NFC string and one matched region
at intersection over union of at least 0.5. Each run sees the same
8,064 anonymous rectangles, including controls. A paired attempt
requires both captures to pass for one model seed. The same amount
appears in three such attempts. The two individual amount columns
and the next two paired columns each have 4,608 attempts. Codes have
1,152 paired attempts and each language has 576.

| Training | Clean amounts | JPEG amounts | Both amounts | Both digits | Both codes | Both Bangla | Both English |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 4,442 | 4,164 | 4,159 | 4,444 | 806 | 540 | 560 |
| Marks | 4,581 | 4,329 | 4,321 | 4,422 | 817 | 536 | 557 |
| JPEG | 4,444 | 4,192 | 4,190 | 4,551 | 828 | 549 | 570 |
| Joint | 4,596 | 4,456 | 4,454 | 4,558 | 812 | 543 | 565 |

## What changed within the pairs

The primary difference gained 247 readings and lost 85. Across three
fits per source the net count improved for 93 sources, fell for 42
and tied for 1,401. The table shows differences in successful attempts
at each seed. Intervals use 5,000 joint resamples of 1,536 sources
with replacement in sorted digest order, NumPy PCG64 seed 8601 and
linear percentiles. Each draw retains all conditions and captures.
The first row is the predeclared primary comparison.

| Comparison | 1217 | 1218 | 1219 | Gains | Losses | Net | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marks − Digits | 60 | 62 | 40 | 247 | 85 | 162 | +3.516 | [+2.300, +4.709] |
| Joint − Marks | 46 | 34 | 53 | 146 | 13 | 133 | +2.886 | [+2.127, +3.689] |
| JPEG − Digits | 9 | 12 | 10 | 53 | 22 | 31 | +0.673 | [+0.195, +1.150] |
| Joint − JPEG | 97 | 84 | 83 | 296 | 32 | 264 | +5.729 | [+4.513, +6.988] |
| Interaction | 37 | 22 | 43 | — | — | 102 | +2.214 | [+1.454, +3.016] |

Interaction is the gain from practicing marks with JPEG exposure
minus the gain without JPEG exposure. It was +1 on 137 attempts,
+2 on two, −1 on 39 and otherwise zero. Joint had the most correct
amounts but lost 16 codes, six Bangla words and five English words
relative to JPEG. The secondary comparison cannot replace the failed
primary decision. A future study should train and test retention of
both simple and grouped numbers alongside letter and code controls.

## Errors on individual captures

Each row below has 9,216 amount readings. All were located. Digit
values ignore script and preserve leading zeroes. Exact digits also
require the original script. Mark placement counts punctuation and
currency separately and can be right despite wrong digits.
Punctuation-only errors disappear if all punctuation is removed.
Script-only errors disappear if decimal scripts are folded. Other
columns can overlap.

| Training | Errors | Marks intact | Punctuation only | Punctuation changed | Currency changed | Digit values exact | Digits exact | Script only | Lost zero |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 610 | 8,686 | 478 | 529 | 2 | 9,087 | 9,086 | 1 | 5 |
| Marks | 306 | 8,986 | 159 | 226 | 5 | 9,069 | 9,069 | 0 | 6 |
| JPEG | 580 | 8,682 | 495 | 525 | 21 | 9,145 | 9,142 | 3 | 1 |
| Joint | 164 | 9,090 | 112 | 126 | 0 | 9,164 | 9,164 | 0 | 2 |

Marks eliminated many punctuation-only errors. Digit values fell
by 18 on the same inputs. The models also still dropped initial
zeroes. A check that discards commas or folds scripts would conceal
some mistakes.

## High scores and repeated errors

The high-score cutoff is 0.99 on the raw word score. Individual wrong
counts use the same 4,608 attempts per capture. Agreement counts each
image once. All three fits must reach that cutoff and give the same
nonempty text and rectangle. There are 3,072 amount images, 3,072
digit images and 768 codes. The final two columns count wrong
agreements on the digit-only and code controls.

| Training | High amount scores | Wrong clean | Wrong JPEG | Agreed amounts | Wrong amounts | Wrong digits | Wrong codes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits | 8,487 | 90 | 146 | 2,783 | 70 | 1 | 31 |
| Marks | 8,338 | 3 | 4 | 2,728 | 1 | 1 | 41 |
| JPEG | 8,626 | 93 | 159 | 2,828 | 65 | 0 | 29 |
| Joint | 8,592 | 5 | 2 | 2,823 | 1 | 0 | 38 |

Marks cut wrong amount agreements from 70 to one while giving up
55 agreements overall. Wrong code agreements rose from 31 to 41.
A high score remains insufficient evidence to accept a number.
All 384 blank attempts per arm stayed blank. All 768 two-value
attempts per arm produced one box overlapping both targets. None
earned an exact reading. Never suppress word cuts on an ordinary
line on the strength of this result.

## Amount success on both captures

Each group of rows below splits the same 4,608 attempts. Type size
is in pixels. Contrast is the original difference in grayscale levels.
Block switches once between scripts. Grouped includes the taka sign,
commas and decimal point. The factors recur within the same sources
and the differences are descriptive.

| Factor | Attempts | Digits | Marks | JPEG | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Type size 17 | 1,152 | 864 | 918 | 884 | 1,029 |
| Type size 23 | 1,152 | 1,044 | 1,126 | 1,047 | 1,138 |
| Type size 29 | 1,152 | 1,112 | 1,135 | 1,115 | 1,141 |
| Type size 35 | 1,152 | 1,139 | 1,142 | 1,144 | 1,146 |
| Style bold | 2,304 | 2,167 | 2,208 | 2,169 | 2,242 |
| Style regular | 2,304 | 1,992 | 2,113 | 2,021 | 2,212 |
| Contrast 96 | 2,304 | 1,940 | 2,056 | 1,967 | 2,178 |
| Contrast 182 | 2,304 | 2,219 | 2,265 | 2,223 | 2,276 |
| Format bare | 2,304 | 2,211 | 2,163 | 2,255 | 2,237 |
| Format grouped | 2,304 | 1,948 | 2,158 | 1,935 | 2,217 |
| Script alternating | 1,152 | 1,038 | 1,083 | 1,043 | 1,111 |
| Script ASCII | 1,152 | 1,060 | 1,100 | 1,063 | 1,130 |
| Script Bengali | 1,152 | 1,000 | 1,031 | 1,029 | 1,083 |
| Script block | 1,152 | 1,061 | 1,107 | 1,055 | 1,130 |
| Digit count 8 | 1,536 | 1,404 | 1,467 | 1,408 | 1,504 |
| Digit count 10 | 1,536 | 1,383 | 1,451 | 1,396 | 1,503 |
| Digit count 12 | 1,536 | 1,372 | 1,403 | 1,386 | 1,447 |
| Leading zero no | 2,304 | 2,096 | 2,163 | 2,102 | 2,230 |
| Leading zero yes | 2,304 | 2,063 | 2,158 | 2,088 | 2,224 |

## Run evidence

Follow the [reproduction guide](../finetune/printed_words/AMOUNTS86-RUN.md).
The [trainer and scorer checks](../eval/print_amounts86_study.py)
at `9c8579d` bind the anonymous batches to original projected field
boxes. Independent training inspection verified 12 final states,
the unchanged 28 frozen entries and all scheduled 2,688 updates per
fit. Every reader changed. GPU measurements on one isolated L40S
used PyTorch 2.8.0 and CUDA 12.8. Training took 60.97–62.11 seconds
per fit, 741.65 seconds total, at up to 2,304.21 MiB allocated and
2,380 MiB reserved.

All twelve observations used batch 32. The 3,024 timed batches
included decoding each PNG, locating the extent, reading it and
synchronizing the GPU. They took 62.79 seconds for 96,768 inputs
or 1,541 rectangles/s, median 20.23 ms and nearest-rank p95
21.33 ms per batch. This excludes process startup, transfer of the
lab archive, saving results, scoring and any service overhead.
Peak observation memory was 126.98 MiB allocated and 208 MiB reserved.
An independent implementation reproduced 104,869 aggregate values,
including the paired estimates, checks and decision. Keep all source
images, states and predictions in private lab storage.

| Receipt | SHA-256 |
| --- | --- |
| Model roster | `1e6c201738a3c6bc2e1884253c874a78f7c5a390ff0a30380328fc9af5a46c0f` |
| Independent model check | `0544ef7b82304ec67a4ffa7bc2d57fdd52c19ecbcee3a36e8b751478d9f971f1` |
| Aggregate score | `7496881784b1cb1a23022dd21f8e0421656b6346d04ee09c62362c64efec6d22` |
| Independent outcomes | `de98e9d5bb4af931829a02744bcab10b9969584fbbe0b258cf4ffce131a8838e` |
