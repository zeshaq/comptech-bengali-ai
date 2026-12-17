# Joint vision and language adaptation on handwriting v1

**Keep the text-only adapter as the development comparison.** Adding
the final four vision attention blocks gave three more exact BPS
composites, four fewer exact BN handwriting lines and three fewer exact
printed lines. It also missed six more visible fields and took 12.7%
longer to train. Neither adaptation preserved stock v1's printed line
accuracy. These are reused development sets with one run per recipe.

## Full adapters on the original blank-paper recipe

The [frozen protocol](../finetune/ocr_adapter/V1VISION41.md) at
`74b8259` compares stock v1, rank-16 LoRA on all 18 language attention
blocks (text), and the same targets plus four vision blocks (joint).
Both adaptations used 15,492 training rows per epoch, including 512
blank-paper controls, with no visible field training. Each used the
final update after two epochs and 3,874 steps. All three read the same
1,316 inputs on one L40S at batch eight, with BF16, SDPA, greedy
`OCR:` decoding and a 256-token limit.

Exact means an uncapped whole-line match after the [prespecified
normalization](../finetune/ocr_adapter/DEFAULT35.md). Gains and losses
count paired transitions to and from exact, including correct abstention
on blanks. The last two columns compare joint with each control.

| Development input | Count | Stock exact | Text exact | Joint exact | From text, gained / lost | From stock, gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verified BN handwriting | 499 | 311 | 313 | 309 | 9 / 13 | 20 / 22 |
| BPS composites | 401 | 8 | 273 | 276 | 10 / 7 | 268 / 0 |
| Printed lines | 128 | 96 | 91 | 88 | 0 / 3 | 1 / 9 |
| Visible fields | 144 | 81 | 111 | 107 | 3 / 7 | 32 / 6 |
| Matched blanks | 48 | 0 | 45 | 43 | 0 / 2 | 43 / 0 |
| Blank paper | 96 | 0 | 96 | 96 | 0 / 0 | 96 / 0 |

### Handwriting

The table gives grapheme error rates (GER) and paired changes in
percentage points. The descriptive 95% intervals use 2,000 paired
resamples of whole folders or sheets with seed 1217. Four BN folders
give limited evidence about generalization. Neither interval for the
primary joint minus text comparison excludes zero.

| Source | Stock GER | Text GER | Joint GER | Joint minus text | Joint minus stock | Text minus stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BN, 4 folders | 4.118% | 3.772% | 3.873% | +0.101 [−0.099, +0.276] | −0.245 [−1.285, +0.297] | −0.346 [−1.186, +0.022] |
| BPS, 41 sheets | 103.080% | 3.474% | 3.247% | −0.228 [−0.570, +0.082] | −99.833 [−118.285, −84.670] | −99.606 [−118.210, −84.410] |

The BN rows below show **exact lines / grapheme edits**. Folder order
follows first appearance. Wording is a separate partition of the same
lines using normalized training text. Folder 2 alone accounted for 43
fewer edits than stock, more than the net reduction of 29. Against text,
joint added 16 edits on the 445 lines outside both wording pools.

| BN subset | Lines | Graphemes | Stock | Text | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 499 | 11,850 | 311 / 488 | 313 / 447 | 309 / 459 |
| Folder 1 | 64 | 1,906 | 36 / 64 | 37 / 64 | 34 / 66 |
| Folder 2 | 98 | 2,067 | 74 / 87 | 76 / 48 | 77 / 44 |
| Folder 3 | 151 | 3,918 | 112 / 78 | 113 / 75 | 113 / 77 |
| Folder 4 | 186 | 3,959 | 89 / 259 | 87 / 260 | 85 / 272 |
| Shared with small training | 23 | 486 | 19 / 10 | 19 / 19 | 19 / 15 |
| Shared only with full training | 31 | 614 | 27 / 25 | 27 / 8 | 27 / 8 |
| Neither | 445 | 10,750 | 265 / 453 | 267 / 420 | 263 / 436 |

BPS had 6,794, 229 and 214 edits per 6,591 reference graphemes in
stock, text and joint order. Insertions can take GER above 100%. Seven
stock responses hit the cap and contributed 1,791 edits. Neither
adaptation hit the cap on BPS.

### Printed numbers and field safety

Each cell counts **correct ordered digit values / correct digits with
original script**. These checks preserve leading zeros and ignore
non-digits. The leading-zero rows are subsets.

| Digit-bearing input | Count | Stock | Text | Joint |
| --- | ---: | ---: | ---: | ---: |
| BN | 28 | 24 / 23 | 26 / 24 | 26 / 23 |
| BPS | 345 | 96 / 11 | 308 / 308 | 312 / 312 |
| BPS with leading zero | 30 | 5 / 1 | 22 / 22 | 24 / 24 |
| Printed lines | 128 | 113 / 112 | 108 / 108 | 109 / 109 |
| Visible fields | 108 | 65 / 47 | 80 / 80 | 77 / 77 |
| Fields with leading zero | 18 | 9 / 9 | 10 / 10 | 12 / 12 |

Against text, joint fixed nine BPS digit sequences and broke five.
On printed lines it fixed one and broke none, but lost three exact
lines. Both adaptations lost correct printed sequences against stock
(five for text, four for joint) and gained none. Printed grapheme
edits were 50, 58 and 54 per 2,596. On the 471 BN and 56 BPS lines
without digits, stock invented digits on zero and five respectively.
Each adaptation did so on one line in each set.

Each matched group has three views of the same field and its blank
background. Joint omitted 19 visible fields versus 13 for text,
including 11 versus seven on the small view. It gained one complete
group and lost four against text.

| Matched check, 48 per row | Stock | Text | Joint |
| --- | ---: | ---: | ---: |
| Normal exact | 30 | 43 | 40 |
| Faint exact | 29 | 38 | 37 |
| Small exact | 22 | 30 | 30 |
| False readings on blanks | 48 | 3 | 5 |
| Blanks with invented digits | 0 | 1 | 4 |
| All four correct | 0 | 25 | 22 |

Both adaptations returned only EOS on all 96 separate paper blanks.

The 144 positive views had 529, 53 and 299 edits per 306 graphemes.
One stock small response accounted for 256 edits. One joint faint
response accounted for 255. Both hit the cap. A post hoc sensitivity
check excluding those two views from **all** arms gives 273, 52 and 43
edits per 300 graphemes. Joint still read fewer of those 142 views
exactly than text (107 versus 110). The main totals retain both failures.

### Cost and verification

| Training | FP32 parameters | Seconds | Training images/s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| Text, `71cd1bb` | 2,506,752 | 1,374.18 | 22.55 | 10,869 / 19,060 |
| Joint, `ce09eec` | 3,096,576 | 1,548.35 | 20.01 | 14,276 / 27,066 |

Time includes validation and saving, excluding startup and loading.
Joint used 31.3% more peak allocated memory. Across the five sets, measured
inference batches for stock, text and joint took 78.60, 60.56 and 63.44
seconds for 25,615, 21,405 and 21,641 generated tokens. These times
exclude loading and warm-up. Lengths and caps limit speed comparisons.

CPU replay reproduced the private report SHA-256
`533cd8dbf82801bbc96c229039f977cf00b57c31b0ac568f330704497d2ad119`.
Four tests passed. A separate recount checked both training reports,
the host-supplied adapter digest, 45 inference files and all paired
counts and intervals across 3,948 observations. The training records
specify the schedule without per-batch or gradient traces. Extra capacity,
different random-number consumption and default Torch nondeterminism
limit causal interpretation.
The parent's prior training is unknown. These checks cannot isolate
the effect of vision updates or establish held-out quality, calibrated
confidence or readiness for Reader or Gateway.
