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

## Printed field rehearsal with and without vision adaptation

**Both field recipes read the same 34 of 48 small fields exactly.**
Each gained four exact readings over its corresponding blank-paper
recipe. Most newly answered small fields were still wrong. Adding
vision adaptation to the field recipe gave nine more exact BPS
composites, eight fewer exact longer printed lines and two fewer
complete field groups.

The [2 × 2 protocol](../finetune/ocr_adapter/V1FIELDS44.md) at
`efcfbe2` uses four final v1 adapters. **T** is text and **V** is
joint from the preceding study. **F** and **VF** use those respective
adaptation targets with 256 of the 512 training blanks replaced by
printed fields. The same development inputs, decoding and uncapped
success rules apply. All four used two epochs and 3,874 updates.

### Small fields and blank safety

Each group shares a background across normal, faint, small and blank
views. A complete group needs three exact readings and a correct blank.

| Event | Count | T | F | V | VF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small omitted | 48 | 7 | 0 | 11 | 1 |
| Small exact | 48 | 30 | 34 | 30 | 34 |
| Normal exact | 48 | 43 | 47 | 40 | 46 |
| Faint exact | 48 | 38 | 44 | 37 | 45 |
| Visible omitted | 144 | 13 | 0 | 19 | 1 |
| Visible exact | 144 | 111 | 125 | 107 | 125 |
| Matched blank false readings | 48 | 3 | 6 | 5 | 6 |
| Matched blanks with digits | 48 | 1 | 3 | 4 | 3 |
| All four correct | 48 | 25 | 30 | 22 | 28 |
| Separate paper false readings | 96 | 0 | 0 | 0 | 0 |

Of T's seven small omissions, F read two exactly and five incorrectly.
It also corrected two nonempty answers. Of V's eleven small omissions,
VF read four exactly, six incorrectly and left one empty. The difference
between the two field effects, (VF − V) − (F − T), was −3 omissions
(−6.25 percentage points) and zero exact readings. The same difference
was −2 matched blank false readings and +1 complete group. All four
adapters emitted only EOS on all 96 separate paper blanks.

Each pair below counts **added / removed** occurrences of the named
event from left to right. Added omissions and false readings are errors.
Twenty groups passed under every recipe and 18 passed under none.

| Pair | Small omitted | Small exact | Visible exact | False read on matched blank | All four correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| T → F | 0 / 7 | 4 / 0 | 14 / 0 | 3 / 0 | 5 / 0 |
| T → V | 4 / 0 | 2 / 2 | 3 / 7 | 2 / 0 | 1 / 4 |
| T → VF | 0 / 6 | 4 / 0 | 14 / 0 | 3 / 0 | 4 / 1 |
| F → V | 11 / 0 | 0 / 4 | 0 / 18 | 0 / 1 | 0 / 8 |
| F → VF | 1 / 0 | 0 / 0 | 1 / 1 | 1 / 1 | 0 / 2 |
| V → VF | 0 / 10 | 4 / 0 | 18 / 0 | 1 / 0 | 7 / 1 |

Visible fields had 53, 19, 299 and 19 edits per 306 graphemes in
T, F, V, VF order. V's faint response at the token limit contributed
255 edits, the only cap in these four arms. Removing just that view
from all four as a sensitivity check leaves 53, 19, 44 and 19 edits
per 302 graphemes. All primary totals retain the failure.

### Handwriting, print and digits

Cells below give **exact lines / grapheme edits**. BN folders follow
first appearance. The wording subsets partition the same 499 lines by
normalized overlap with the two training pools.

| Input | Lines | Graphemes | T | F | V | VF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BN | 499 | 11,850 | 313 / 447 | 312 / 447 | 309 / 459 | 310 / 453 |
| Folder 1 | 64 | 1,906 | 37 / 64 | 36 / 61 | 34 / 66 | 34 / 63 |
| Folder 2 | 98 | 2,067 | 76 / 48 | 75 / 50 | 77 / 44 | 79 / 48 |
| Folder 3 | 151 | 3,918 | 113 / 75 | 115 / 72 | 113 / 77 | 110 / 80 |
| Folder 4 | 186 | 3,959 | 87 / 260 | 86 / 264 | 85 / 272 | 87 / 262 |
| Shared with small training | 23 | 486 | 19 / 19 | 19 / 19 | 19 / 15 | 19 / 18 |
| Shared only with full training | 31 | 614 | 27 / 8 | 27 / 8 | 27 / 8 | 27 / 11 |
| Neither | 445 | 10,750 | 267 / 420 | 266 / 420 | 263 / 436 | 264 / 424 |
| BPS | 401 | 6,591 | 273 / 229 | 268 / 240 | 276 / 214 | 277 / 218 |
| Longer print | 128 | 2,596 | 91 / 58 | 96 / 45 | 88 / 54 | 88 / 59 |

The next table gives **gained / lost** successes. GER changes are
right minus left in percentage points with descriptive 95% intervals
from the same 2,000 paired resamples of four folders or 41 sheets.

| Pair | BN exact | BPS exact | Print exact | Print digit values | BN GER change | BPS GER change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T → F | 4 / 5 | 5 / 10 | 6 / 1 | 2 / 3 | 0.000 [−0.103, +0.100] | +0.167 [−0.015, +0.370] |
| T → V | 9 / 13 | 10 / 7 | 0 / 3 | 1 / 0 | +0.101 [−0.099, +0.276] | −0.228 [−0.570, +0.082] |
| T → VF | 10 / 13 | 13 / 9 | 1 / 4 | 0 / 3 | +0.051 [−0.025, +0.108] | −0.167 [−0.505, +0.143] |
| F → V | 9 / 12 | 15 / 7 | 1 / 9 | 3 / 1 | +0.101 [−0.128, +0.222] | −0.394 [−0.777, −0.017] |
| F → VF | 11 / 13 | 18 / 9 | 1 / 9 | 0 / 2 | +0.051 [−0.066, +0.172] | −0.334 [−0.720, +0.031] |
| V → VF | 9 / 8 | 5 / 4 | 1 / 1 | 0 / 4 | −0.051 [−0.239, +0.117] | +0.061 [−0.109, +0.255] |

V and VF tied at 88 exact printed lines, yet VF broke four ordered
digit sequences and fixed none. All digit value successes below also
preserved digit script except on BN, where script matches were
24, 24, 23 and 24 respectively. Leading-zero rows are subsets.

| Ordered digit values correct | Count | T | F | V | VF |
| --- | ---: | ---: | ---: | ---: | ---: |
| BN | 28 | 26 | 26 | 26 | 26 |
| BPS | 345 | 308 | 305 | 312 | 312 |
| BPS with leading zero | 30 | 22 | 22 | 24 | 25 |
| Longer print | 128 | 108 | 107 | 109 | 105 |
| Visible fields | 108 | 80 | 91 | 77 | 92 |
| Fields with leading zero | 18 | 10 | 12 | 12 | 13 |

### Cost and independent checks

| Adapter | Training seconds | Training images/s | Peak allocated / reserved MiB | Measured inference seconds | Generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| T | 1,374.18 | 22.55 | 10,869 / 19,060 | 60.56 | 21,405 |
| F | 1,368.54 | 22.64 | 10,869 / 19,060 | 60.49 | 21,394 |
| V | 1,548.35 | 20.01 | 14,276 / 27,066 | 63.44 | 21,641 |
| VF | 1,538.91 | 20.13 | 14,276 / 27,066 | 63.14 | 21,428 |

VF took 12.4% longer to train than F. Each arm read 1,316 inputs
in 166 measured batches on the same L40S. Inference totals exclude
loading and warm-up and depend on output lengths. Peak allocated
inference memory reached 2,501 MiB for each arm.

Ten scorer tests passed. CPU replay reproduced report SHA-256
`1c34d5dad04d1b2a3170e6f12433c8de3a285de0d395572cdc5dd4fc6fd38aa6`.
VF's supplied adapter SHA-256
`0891c2028361b547faa8d108e4653b0099a01f71d955bf792c20a97f1d34a51c`
matched the training and inference records. An independent recount
checked four training reports and 60 inference files, including all
5,264 predictions, 664 measured batches, six paired comparisons,
interaction counts and resampled intervals.

Each recipe has one default nondeterministic fit. Replacing blanks
also changes the weight of EOS targets and adds 712 supervised tokens
per epoch. Two single-digit BPS development targets occur in the
training fields. The cluster intervals describe input variation only.
Training revisions, capacity, random-number consumption and reuse
of development data limit attribution. These observations provide
no held-out or service-readiness evidence.
