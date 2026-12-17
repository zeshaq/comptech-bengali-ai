# Local changes to handwriting during training

**We could not establish an improvement on the primary test.** Adding
both shape and stroke variation to the original training routine saved
33 grapheme edits across 49,356 repeated reference graphemes. A fresh
run of the unchanged training method differed from the archive by
36 edits. Only the separate experiment combining all three models
with the fixed character prior showed a clear gain over that same
decoder on the control fits. Test that combination on whole pages
before drawing a conclusion about handwriting documents.

## Four ways to train, three seeds each

The [training plan](../finetune/hand_lines/WRITER-VARIATION.md) kept
all 11,234 fitting lines, labels, batch order, initialization, global
changes and random draws paired within each seed. Shape adds smooth
local perturbations to horizontal spacing and baseline. Stroke varies
ink thickness. Both applies the two together. Each logical-order
recognizer trained from scratch for 64 epochs and 11,456 updates.
Freeze all twelve final checkpoints before any diagnostic observation.

[BN-HTRd v4](../finetune/hand_lines/DATA.md) by Md Ataur Rahman et al.
is used under CC BY 4.0. See that source record for modifications and
the original **training-only** split. Eight whole writer folders contain
702 reserved diagnostic lines. The nested 564 have less wording overlap
with training. These sources and earlier results informed the research
question. Each seed reads the same lines. The three runs provide no
additional writers. Continue to treat them as development evidence.

## Primary outcome on the 564 less familiar lines

Grapheme edits from greedy decoding. Each of the first three columns
has 16,452 reference graphemes. The pooled change is in percentage
points relative to Original, with lower preferable.

| Training | 1217 | 1218 | 1219 | Sum | Change | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1,775 | 1,761 | 1,825 | 5,361 | — | — |
| Shape | 1,770 | 1,742 | 1,766 | 5,278 | −0.168 | −0.403 to +0.095 |
| Stroke | 1,793 | 1,742 | 1,774 | 5,309 | −0.105 | −0.444 to +0.206 |
| Both | 1,820 | 1,742 | 1,766 | 5,328 | −0.067 | −0.361 to +0.169 |

The combined change was +45, −19 and −59 edits by seed, with fewer
edits in five writer folders and more in three. Of 1,692 paired line
readings, 509 improved, 493 worsened and 690 tied. The interaction,
Both minus Shape minus Stroke plus Original, was +0.207 points
(−0.117 to +0.497). None of these intervals excludes zero on the
primary subset. They enumerate the distribution of 8⁸ joint resamples
of the eight writer folders. One resample had no primary digit
references and was omitted only from the affected ratios.

| Greedy counts | Original | Shape | Stroke | Both |
| --- | ---: | ---: | ---: | ---: |
| Whole lines after normalization / 1,692 | 402 | 410 | 386 | 412 |
| Literal lines / 1,692 | 384 | 393 | 372 | 392 |
| Code point edits / 78,162 | 6,840 | 6,758 | 6,811 | 6,791 |
| Word edits / 12,528 | 3,234 | 3,189 | 3,222 | 3,203 |
| Correct conjuncts / 3,678 | 2,872 | 2,848 | 2,861 | 2,858 |
| Exact digit sequences / 225 | 138 | 130 | 142 | 136 |
| Correct digit values / 225 | 188 | 179 | 195 | 186 |
| Invented digits / 1,467 other lines | 10 | 13 | 17 | 13 |

Both gained 120 whole normalized readings and lost 110. It recovered
201 conjuncts but lost 215. Exact digit sequences had 11 gains and
13 losses, values 10 gains and 12 losses. It introduced digits on
seven additional readings and removed them on four. The one line
with an unseen code point remained in the assessment.

The [archived logical fits](HAND-LINES.md) made 5,325 primary edits.
The new controls changed 1,286 literal outputs and 1,270 normalized
ones. Matching random streams therefore did not reproduce individual
readings. The paired control trained with this experiment is the
baseline. Across all 702 lines the control changed 1,473 literal
outputs out of 2,106. Treat small training effects with caution.

### Familiar wording

Across the other 138 lines, the four methods made 620, 576, 591 and
574 edits out of 10,503 repeated graphemes. The Both change here
was −0.438 points (−0.852 to −0.218). On all 702 lines counts were
5,981, 5,854, 5,900 and 5,902 of 59,859. The Both effect was −0.132
points (−0.403 to +0.071). Whole normalized lines rose from 610 to
628, while exact digit sequences fell from 172 to 167 of 273 and
invented digits rose from 11 to 17 of 1,833. Do not use the
larger gain on familiar phrases to estimate performance on new prose.

## Secondary ensemble results

Average the three per-frame probability distributions and apply the
[fixed decoding rules](HAND-BEAM.md). These rows use a single reading
of each of the 564 primary lines. The last six columns concern only
the final decoder with a prior learned from the fitting labels.

| Training | Greedy edits | Beam edits | With prior | Exact lines | Literal | Conjuncts | Digits | Values | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1,883 | 1,517 | 1,438 | 178 | 170 | 1,033 | 42 | 58 | 1 |
| Shape | 1,709 | 1,535 | 1,407 | 180 | 176 | 1,032 | 45 | 61 | 2 |
| Stroke | 2,214 | 1,532 | 1,465 | 166 | 163 | 1,026 | 47 | 62 | 2 |
| Both | 1,670 | 1,519 | 1,358 | 191 | 183 | 1,032 | 46 | 62 | 2 |

Both minus Original was −1.295 points for ensemble greedy (−1.942
to −0.667), +0.012 for acoustic beam (−0.400 to +0.398) and −0.486
for beam with prior (−0.918 to −0.252). With the prior, six folders
improved, one tied and one worsened. The method gained 43 normalized
lines and lost 30. Only 46 of 75 digit sequences were right, and
two of 489 other readings invented digits. On all 702 lines, the
same four ensembles with the prior made 1,581, 1,528, 1,601 and
1,485 edits out of 19,953. These secondary comparisons have no
multiplicity adjustment and are sensitive to the decoding choice.

## Cost and independent checks

One isolated L40S ran all twelve fits, totaling 5,517.23 seconds of
training and 5,532.02 seconds including measured overhead. Peak GPU
allocation and reservation were 3,718.43 and 5,232 MiB. The 288
diagnostic batches took 4.456 seconds of forward and greedy work
and 0.436 seconds of additional copies. Model loading, preparation
and warmup totaled 23.692, 0.391 and 3.292 seconds respectively.
A workstation disconnect after one completed fit was recovered from
the existing host files with checksum verification. No fit was repeated.

The [model inventory](../eval/line_variation_seal.py) and
[emission verifier](../eval/line_variation_decode.py) checked all
8,424 GPU paths. Python and native CPU implementations agreed on
all 33,696 path decisions before scoring. An independent probability
implementation matched every path and a separate scorer reproduced
all 18,428 report entries. Host replays ran concurrently on separate
CPU cores. See [matched timing](HAND-BEAM-TIMING.md) for controlled
performance numbers.

| Private receipt | SHA-256 |
| --- | --- |
| Twelve models | `6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d` |
| Emissions | `bf6ad38f1c6b374708f3043c2c023ec0087074baeff59597d87a92e5221fc1ab` |
| Aggregate | `525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c` |
