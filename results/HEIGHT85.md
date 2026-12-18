# Learning vertical emphasis did not improve handwriting

**Keep the original handwriting network.** Adaptive weighting added
43 grapheme edits across three paired runs on 564 less familiar lines.
The pooled rate went from 10.653% to 10.740%, **+0.087 percentage
points** with a paired 95% interval of **−0.094 to +0.397**. Only one
seed improved. The model lost seven net exact lines, 29 correctly
read conjuncts and 12 exact digit sequences. Five of the seven
[research checks](../finetune/hand_lines/HEIGHT85.md) failed.

We trained six models from scratch on 11,234 BN-HTRd v4 lines using
the [same combined shape and stroke augmentation](HAND-VARIATION.md).
See the [source, attribution and modifications](../finetune/hand_lines/DATA.md)
for this CC BY 4.0 dataset by Md Ataur Rahman et al. The 702
diagnostic lines are repeated observations from eight held folders
within the training material. They include the one line containing
an unseen code point, which no route got right. No user scans entered
these fits.

## The comparison

Each reader adds 1,024 weights that control the contribution of six
vertical positions in each feature column before the final height
reduction. Uniform holds the multiplier at one. Adaptive learns the
weights from the same recognition loss. Both started at the same
function. The only planned difference was whether the weights could
change. Neither fit selected checkpoints on the diagnostic lines.

The primary comparison pools the three **individual greedy** readings
within each folder. They are repeated observations of the same 564
lines. The ensemble rows instead average probabilities at each frame
and produce one reading per line. Beam uses width 16. Prior adds the
original character four-gram fitted on the training split. Intervals
use all 8⁸ equally likely ordered draws of folders with replacement
and nearest ranks. A draw with no numeric reference affects only the
associated ratio.

Every pair below reads **Uniform → Adaptive**. Complete means exact
after the original normalization. Literal readings retain the original
spelling and whitespace. Digits require the original script. Values
preserve the digit sequence and leading zeroes while ignoring script.
An invention is a line with new digits where none were present.
Rates and intervals are Adaptive minus Uniform in percentage points.
Multiply the listed denominators by three for pooled rows.

### Less familiar wording

There are 564 lines with 16,452 graphemes, 4,176 words, 26,054 code
points and 1,226 conjuncts. There are 75 lines with digits and 489
without them.

| Reading | Grapheme edits | Complete | Literal | Word edits | Code point edits | Conjuncts | Digits | Values | Inventions | GER change in points | 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 5,258 → 5,301 | 417 → 410 | 390 → 393 | 3,158 → 3,216 | 6,752 → 6,790 | 2,901 → 2,872 | 145 → 133 | 189 → 185 | 15 → 15 | +0.087 | −0.094 to +0.397 |
| 1217 | 1,771 → 1,740 | 134 → 156 | 127 → 149 | 1,049 → 1,044 | 2,292 → 2,241 | 961 → 976 | 48 → 47 | 65 → 64 | 4 → 4 | −0.188 | −0.510 to +0.490 |
| 1218 | 1,778 → 1,787 | 142 → 130 | 134 → 125 | 1,063 → 1,100 | 2,267 → 2,298 | 966 → 955 | 47 → 43 | 61 → 61 | 6 → 4 | +0.055 | −0.291 to +0.386 |
| 1219 | 1,709 → 1,774 | 141 → 124 | 129 → 119 | 1,046 → 1,072 | 2,193 → 2,251 | 974 → 941 | 50 → 43 | 63 → 60 | 5 → 7 | +0.395 | +0.181 to +0.791 |
| Mean, greedy | 1,887 → 2,286 | 113 → 63 | 102 → 59 | 1,142 → 1,404 | 2,256 → 2,597 | 983 → 973 | 47 → 42 | 60 → 54 | 2 → 1 | +2.425 | +1.495 to +2.809 |
| Mean, beam | 1,500 → 1,541 | 175 → 159 | 41 → 44 | 898 → 931 | 1,941 → 1,966 | 1,000 → 990 | 48 → 45 | 64 → 62 | 3 → 2 | +0.249 | +0.014 to +0.706 |
| Mean, prior | 1,418 → 1,411 | 176 → 176 | 171 → 170 | 816 → 836 | 1,860 → 1,861 | 1,034 → 1,035 | 46 → 44 | 61 → 59 | 2 → 1 | −0.043 | −0.277 to +0.396 |

The average-probability greedy decoder was particularly sensitive.
It added 399 edits even though the separate seeds summed to 43
additional edits. The character prior recovered seven net edits
relative to Uniform in that same decoding mode, with two fewer exact
digit sequences. This secondary result does not justify changing the
architecture.

### Other wording

The 138 remaining lines have 3,501 graphemes, 858 words, 5,461 code
points, 268 conjuncts and 16 digit-bearing lines. There are 122 lines
without digits.

| Reading | Grapheme edits | Complete | Literal | Word edits | Code point edits | Conjuncts | Digits | Values | Inventions | GER change in points | 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 606 → 586 | 218 → 221 | 217 → 221 | 352 → 349 | 780 → 757 | 717 → 728 | 31 → 32 | 44 → 42 | 1 → 3 | −0.190 | −0.497 to +0.683 |
| 1217 | 214 → 188 | 68 → 72 | 68 → 72 | 123 → 113 | 269 → 244 | 237 → 244 | 11 → 13 | 15 → 15 | 1 → 0 | −0.743 | −1.600 to +0.526 |
| 1218 | 200 → 203 | 71 → 72 | 71 → 72 | 121 → 122 | 262 → 259 | 241 → 242 | 10 → 9 | 15 → 13 | 0 → 1 | +0.086 | −0.427 to +1.106 |
| 1219 | 192 → 195 | 79 → 77 | 78 → 77 | 108 → 114 | 249 → 254 | 239 → 242 | 10 → 10 | 14 → 14 | 0 → 2 | +0.086 | −0.531 to +1.313 |
| Mean, greedy | 208 → 272 | 65 → 51 | 62 → 51 | 126 → 167 | 243 → 304 | 248 → 247 | 10 → 11 | 14 → 14 | 0 → 0 | +1.828 | +0.982 to +3.568 |
| Mean, beam | 170 → 161 | 81 → 83 | 36 → 44 | 96 → 95 | 215 → 213 | 246 → 248 | 10 → 12 | 15 → 15 | 0 → 0 | −0.257 | −0.713 to +0.761 |
| Mean, prior | 125 → 132 | 101 → 94 | 101 → 94 | 67 → 76 | 183 → 189 | 256 → 254 | 12 → 12 | 16 → 16 | 0 → 0 | +0.200 | −0.084 to +0.538 |

### All lines

All 702 lines have 19,953 graphemes, 5,034 words, 31,515 code points
and 1,494 conjuncts, with 91 lines with digits and 611 without.

| Reading | Grapheme edits | Complete | Literal | Word edits | Code point edits | Conjuncts | Digits | Values | Inventions | GER change in points | 95% limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled | 5,864 → 5,887 | 635 → 631 | 607 → 614 | 3,510 → 3,565 | 7,532 → 7,547 | 3,618 → 3,600 | 176 → 165 | 233 → 227 | 16 → 18 | +0.038 | −0.106 to +0.285 |
| 1217 | 1,985 → 1,928 | 202 → 228 | 195 → 221 | 1,172 → 1,157 | 2,561 → 2,485 | 1,198 → 1,220 | 59 → 60 | 80 → 79 | 5 → 4 | −0.286 | −0.638 to +0.284 |
| 1218 | 1,978 → 1,990 | 213 → 202 | 205 → 197 | 1,184 → 1,222 | 2,529 → 2,557 | 1,207 → 1,197 | 57 → 52 | 76 → 74 | 6 → 5 | +0.060 | −0.196 to +0.345 |
| 1219 | 1,901 → 1,969 | 220 → 201 | 207 → 196 | 1,154 → 1,186 | 2,442 → 2,505 | 1,213 → 1,183 | 60 → 53 | 77 → 74 | 5 → 9 | +0.341 | +0.153 to +0.625 |
| Mean, greedy | 2,095 → 2,558 | 178 → 114 | 164 → 110 | 1,268 → 1,571 | 2,499 → 2,901 | 1,231 → 1,220 | 57 → 53 | 74 → 68 | 2 → 1 | +2.320 | +1.605 to +2.786 |
| Mean, beam | 1,670 → 1,702 | 256 → 242 | 77 → 88 | 994 → 1,026 | 2,156 → 2,179 | 1,246 → 1,238 | 58 → 57 | 79 → 77 | 3 → 2 | +0.160 | −0.016 to +0.480 |
| Mean, prior | 1,543 → 1,543 | 277 → 270 | 272 → 264 | 883 → 912 | 2,043 → 2,050 | 1,290 → 1,289 | 58 → 56 | 77 → 75 | 2 → 1 | 0 | −0.202 to +0.357 |

## Gains and losses

Adaptive improved grapheme edits on 488 of the 1,692 primary
line readings, tied on 704 and worsened 500. Reductions totaled
820 edits and increases totaled 863. Code point edits fell by 963
on improving lines and rose by 1,001 on worsening lines. Word
edits fell by 509 and rose by 567. Digit values changed on 50
readings and script alone changed on 12.

Each cell below is gained / lost. Words and code points count
correctly aligned reference positions. Those transitions exclude
insertions and need not equal the change in edit count. Added
inventions are adverse. Eight new invented-digit lines replaced
eight removals in the primary comparison.

| Population, method | Complete | Literal | Word positions | Code points | Conjuncts | Digits | Values | Inventions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Less familiar, pooled | 112 / 119 | 118 / 115 | 702 / 748 | 1,511 / 1,510 | 192 / 221 | 8 / 20 | 12 / 16 | 8 / 8 |
| Less familiar, prior | 27 / 27 | 27 / 28 | 118 / 137 | 289 / 289 | 30 / 29 | 2 / 4 | 2 / 4 | 0 / 1 |
| Overlap, pooled | 36 / 33 | 36 / 32 | 94 / 100 | 151 / 136 | 35 / 24 | 3 / 2 | 2 / 4 | 3 / 1 |
| Overlap, prior | 2 / 9 | 2 / 9 | 5 / 16 | 13 / 19 | 3 / 5 | 0 / 0 | 0 / 0 | 0 / 0 |
| All, pooled | 148 / 152 | 154 / 147 | 796 / 848 | 1,662 / 1,646 | 227 / 245 | 11 / 22 | 14 / 20 | 11 / 9 |
| All, prior | 29 / 36 | 29 / 37 | 123 / 153 | 302 / 308 | 33 / 34 | 2 / 4 | 2 / 4 | 0 / 1 |

Grapheme edit changes by anonymous folder on less familiar wording
follow the same order in each row. Negative is better. The pooled
error count improved in two folders and worsened in six.

| Method | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy-1217 | −27 | −18 | +6 | −11 | 0 | +10 | −8 | +17 |
| greedy-1218 | −3 | −7 | −9 | +12 | 0 | +16 | +4 | −4 |
| greedy-1219 | +10 | +3 | +7 | +18 | +7 | −5 | +19 | +6 |
| pooled | −20 | −22 | +4 | +19 | +7 | +21 | +15 | +19 |
| greedy | +156 | +19 | +19 | +130 | −3 | +28 | +49 | +1 |
| beam | −2 | +8 | +7 | +6 | −2 | +16 | +13 | −5 |
| prior | −4 | +1 | −1 | −21 | −1 | 0 | +14 | +5 |

## Why the paired control matters

The disabled gate stayed exactly zero. The initial common parameters,
permutations, augmentation streams and CUDA random-state digests
matched the corresponding archived Both runs. Device probes on
seed 1217 checked FP32 and BF16 identity and the expected gradients.
An independent CPU reconstruction reproduced the three initial states
and every minibatch and augmentation plan. The first recorded mean
epoch losses were already higher for Uniform by 0.001407, 0.001087
and 0.000028 in seed order. All 192 paired epoch losses differed.
Uniform still executes the additional convolution and scaling, and
includes the zero parameters in clipping and optimization. Neither
trainer requested global deterministic algorithms. The receipts
cannot isolate the first differing update or its cause.

Compared with the original Both archive, Uniform saved 70 pooled
individual greedy edits on the less familiar subset (−49, +36 and
−57 by seed). Ensemble greedy added 217 and beam saved 19.
Uniform added 60 edits with the prior, from 1,358 to 1,418, and lost
15 normalized exact lines, from 191 to 176. Adaptive recorded 1,411
edits and 176 exact lines with that prior. The matched control
measures the effect of enabling the gate in the new computation.
The archived readers remain the operating comparison.

## GPU and verification record

Each 6,767,749-parameter network completed 64 epochs, 11,456 updates
and 718,976 line presentations on one isolated L40S. The fits used
BF16 convolutional autocast and FP32 recurrent layers and CTC.
Observation ran in FP32 in 24 batches per tag, including tails
of 18, 10 and two lines. Observation peaks were 447.85 MiB allocated
and 1,202 MiB reserved each. The observed device returned to 45,458
MiB free. Timings are per run. The synchronized forward block includes
input movement, frame decisions and path recording. The next column
measures copying logits to the CPU. Throughput excludes loading,
warmup, that second copy, disk I/O and language decoding.

| Tag | Final gate norm | Training s | Training lines/s | Fit allocated MiB | Fit reserved MiB | Forward ms /702 | Copy ms /702 | Forward lines/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform-1217 | 0.00000 | 461.89 | 1,556.6 | 3,745.43 | 4,992 | 367.92 | 35.38 | 1,908.0 |
| Adaptive-1217 | 2.30147 | 460.86 | 1,560.1 | 3,745.43 | 4,992 | 368.35 | 35.35 | 1,905.8 |
| Adaptive-1218 | 2.20469 | 461.72 | 1,557.2 | 3,732.88 | 5,008 | 370.69 | 36.83 | 1,893.8 |
| Uniform-1218 | 0.00000 | 461.95 | 1,556.4 | 3,732.88 | 5,008 | 369.86 | 36.64 | 1,898.0 |
| Uniform-1219 | 0.00000 | 461.96 | 1,556.4 | 3,745.18 | 5,004 | 367.89 | 35.17 | 1,908.2 |
| Adaptive-1219 | 2.03637 | 461.53 | 1,557.8 | 3,745.18 | 5,004 | 370.10 | 36.92 | 1,896.8 |

All 4,212 GPU readings and frame decisions passed replay. The
compiled and Python decoders agreed on all 16,848 checked paths.
There were no malformed markers in either route. Native decoding
took 8.23 and 8.56 seconds for Uniform and Adaptive, and the Python
checks took 68.12 and 69.06 seconds. The jobs ran concurrently on
separate CPU cores. These are consistency checks under load.
An independent reconstruction matched 8,192 metric fields and all
420 intervals. See the [execution instructions](../finetune/hand_lines/HEIGHT85-RUN.md).

| Evidence | SHA-256 |
| --- | --- |
| Device identity and gradient probe | `143d71c1697ba0631be47da409c18ce26c08b376dd327d0ed15548f9a71eac3f` |
| Six-model lock | `6d489bd01461502536adf867d126955f5dcf24d870cc01f69d1ebd6a5463eff4` |
| Independent training check | `fab96d8cd0b4063ffe781e12a749a1e94025e150d5c40581303f440f161228eb` |
| Independent check against original fits | `aa997dff42d453e38c4e7150e08ce0eb59f8909d54e7d1cbf0ffb7c96a6d1bb4` |
| Six observation receipts | `d6f7af5f2962154c4a3cc92dde5bf4bb2140d70f464e2e91ba24cfae6a85e478` |
| Uniform native | `a83209cd5345ecaab8b0855461cda3991b8f2b063cd7717dc5664c0272173de0` |
| Uniform Python | `0d10e450d5c6f933456dc067404ae12b0a004a367df5b1541cc0dad14c9123fd` |
| Adaptive native | `1955c6f332f7ac9d89aaeb6ed4ab333bae0710b498e97569f0bbaa00c5ffd1c8` |
| Adaptive Python | `e2139e58e94a621d1d63c3e03d0c63dbb580d296a677dc82fd0d4ca053f7f9f6` |
| Paired outcome | `144d202195c53bf3546c4dc5ebd2d90a96bffe9cead5089d10854173e1dbba67` |
| Independent score replay | `d0ce9e84596e6ac94808e05489f9f85f431b47849ffd4d12a18a97bf6b8e0b7d` |
