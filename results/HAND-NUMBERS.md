# Handwritten Bengali numbers in prelocated fields

**Varied training raised four-view exactness from 3.39% to 71.40%** on the [BanglaLekha-Isolated transfer panel](HAND-NUMBER-PROTOCOL.md). The paired difference was **+68.01 percentage points** with a 95% form-resampling interval of **+64.74 to +71.23**. High-scoring false readings on unrelated fields increased. The experiment does not justify automatic acceptance or deployment.

## Frozen comparison

The [paired training sets](../finetune/hand_numbers/TRAINING.md) contain 71,936 synthetic fields each, including 8,992 blanks, from 281 BPS2025 training sheets. Both arms share targets, glyphs and centers. Varied changes paper, contrast, blur, size and ruling together. The [599,571-parameter recognizer](../finetune/hand_numbers/MODEL.md) trained from scratch for 16 epochs per fit. Each seed pair shared initialization, example order and scale draws. All six final states were locked before inference.

Each of 570 held-out forms provides a reference of one to six digits, rendered in normal, faint and small views, plus a blank background. **Complete** requires all four literal transcriptions, including the empty blank. Greedy decoding allows only Bengali digits and empty output. Every field counted, without length correction or abstention. **Pairs below give plain / varied counts** except the gain and loss column.

| Seed | Complete /570 | Gained / lost forms | Normal /570 | Faint /570 | Small /570 | Blank /570 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1217 | 1 / 410 | 409 / 0 | 7 / 480 | 1 / 443 | 5 / 465 | 4 / 570 |
| 1218 | 10 / 408 | 398 / 0 | 235 / 472 | 11 / 451 | 182 / 460 | 256 / 557 |
| 1219 | 47 / 403 | 357 / 1 | 436 / 479 | 47 / 442 | 444 / 461 | 555 / 570 |

Plain completed 58 and varied 1,221 of 1,710 form-seed observations. Requiring only the positive views gave 59 / 1,222. One form passed every plain fit and 344 passed every varied fit. All varied fits failed on 107 forms. We averaged paired differences within each form, then resampled 570 whole forms with replacement 10,000 times (seed 1217, nearest ranks). The interval conditions on these three seed pairs and sampled forms.

## Transfer errors and subgroups

Across 5,130 positive readings per arm, exact counts rose from 1,368 to 4,153 and omissions fell from 45 to 16. Unit-cost digit edits fell from 13,709 to 1,364 per 18,360 reference digits (74.67% to 7.43%). Outputs exceeded six digits 1,268 / 15 times. False readings on matching blanks fell from 895 to 13 per 1,710. All 13 varied blank errors came from seed 1218. Even on normal views, 33 readings correct under plain became wrong under varied, against 786 gains.

| Complete by reference | Form-seed observations | Plain | Varied |
| --- | ---: | ---: | ---: |
| 1 digit | 270 | 37 | 239 |
| 2 digits | 270 | 12 | 200 |
| 3 digits | 270 | 6 | 206 |
| 4 digits | 300 | 2 | 217 |
| 5 digits | 300 | 1 | 183 |
| 6 digits | 300 | 0 | 176 |
| Multi-digit leading zero | 144 | 3 | 81 |
| Any repeated digit | 600 | 10 | 414 |
| Adjacent repeat | 390 | 8 | 250 |

Subgroups overlap. Among 432 leading-zero readings, 96 / 300 were exact. An initial zero was the sole omission in exactly two readings per arm, counting only otherwise correct strings. Consecutive repeats reuse the same source glyph within a form.

**Exploratory label overlap.** Training contained the exact ordered string on 339 forms, including all 270 one- through three-digit forms. The remaining 231 comprised 39 four-digit, 93 five-digit and 99 six-digit forms. Length confounds any comparison of familiar and unfamiliar strings. No fitted transfer image matched any training array row.

| Seed | Normal exact on 231 unseen strings, plain / varied | Complete on 231, plain / varied |
| ---: | ---: | ---: |
| 1217 | 5 / 181 | 0 / 144 |
| 1218 | 96 / 174 | 0 / 146 |
| 1219 | 148 / 172 | 2 / 134 |

## Secondary panels and score risk

The [BPS development check](../eval/bps_fields.py) has 41 reserved sheets, each with a single digit and a three-digit field. All 82 strings occurred in training. Sheets, source file hashes and fitted pixels were disjoint. Complete counts per 82 were 0 / 52, 2 / 48 and 12 / 52 in seed order. Both cases were complete on 0 / 13, 0 / 12 and 0 / 13 sheets. Across seeds, normal, faint, small and blank exact counts per 246 were respectively 76 / 235, 15 / 234, 23 / 155 and 81 / 238. Positive readings incurred 1,876 / 163 edits per 1,476 digits and 13 / 2 omissions per 738 readings. Small ink had a median fitted height of 8 px versus 20 px on transfer, measured four gray levels below its paired blank. Cross-panel comparisons are descriptive.

Raw CTC probability sums the paths for the greedy output. At the fixed 0.99 threshold, transfer positives had 23 wrong among 526 high scores for plain and 134 among 3,436 for varied. Coverage rose from 10.25% to 66.98%. On BPS positives those counts were 1 of 29 and 11 of 552. Neither panel had a high-scoring nonempty answer on matching blanks. Two transfer positives received the same wrong answer at or above 0.99 from all three varied fits. These probabilities do not establish calibrated confidence.

The [invented controls](../eval/hand_negative.py) have 16 groups per class at two sizes, repeated under three seeds. With no Bengali digit present, every nonempty output is a false reading.

| Control, 96 readings each | Nonempty, plain / varied | Nonempty at ≥0.99, plain / varied |
| --- | ---: | ---: |
| ASCII numbers | 96 / 96 | 12 / 31 |
| Bengali letters | 96 / 96 | 18 / 31 |
| Latin letters | 89 / 91 | 9 / 25 |
| Punctuation | 72 / 50 | 16 / 14 |
| Symbols | 91 / 94 | 27 / 41 |
| Rules or speckles | 55 / 51 | 0 / 1 |
| Blank | 32 / 0 | 0 / 0 |
| **Total per 672** | **531 / 478** | **82 / 143** |

The 32 blank PNGs became 16 distinct fitted inputs. Sixteen normalized to the identical white blank used in plain training. The table keeps all observations. All nonblank controls remained distinct. Plain preserved the ordered decimal digits on 8 of 96 ASCII-number readings and varied on 11. On the separate 96 mixed-script readings, both arms preserved 6 values each. Literal mixed-script output is impossible with this alphabet.

## Runtime and independent audit

On one L40S, the six training loops took 104.59–106.10 s each (10,848–11,005 fields/s). Peak allocated / reserved GPU memory was 3,041 / 3,280 MiB. Final mean normalized CTC loss ranged from 0.000202 to 0.000321 for plain and 0.000516 to 0.000631 for varied. Lower training loss did not predict better transfer.

With FP32 inference and batch 128, median warm transfer-panel time was 122.7 ms for 2,280 fields (18,581 fields/s). This includes device transfer, decoding and probability calculation. Median image preparation took another 825.4 ms. Median model load was 190.0 ms. The timed pass excludes load, preparation, warmup and file output. Plain 1218 had a 2.20 s load and one 121.3 ms batch, extending its pass to 240.4 ms. Both timings are included. Inference peaks were 365 / 512 MiB allocated / reserved. These are allocator measurements and offline timings.

The [scorer](../eval/hand_numbers.py) at `25396c0` replayed byte for byte on CPU. An independent readback checked training arrays and provenance, paired initialization and plan digests, six distinct finite final states with 4,496 updates in every batch-normalization counter, panel pixels and fitted digests, timing order and all 17,184 ordered predictions. Independently calculated subgroup counts, digit edits, paired changes and the interval agreed. The audit used recorded probabilities without rerunning inference or training.

| Private artifact | SHA-256 |
| --- | --- |
| Six-model lock | `82efcf7061d6b394b29a7237516368290ffe364dc5e42bcf6ebcf2711dd32bce` |
| Aggregate score | `fa4445ff2ca423d58fea39977d046a198ee56a9682d49e7e30d8818747b30fa4` |

Form separation cannot prove writer separation. Composed isolated glyphs and already located fields leave connected handwriting, field detection, page layouts, script identification and native word evidence untested.
