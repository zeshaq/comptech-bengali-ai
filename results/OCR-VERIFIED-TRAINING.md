# Handwriting rehearsal from two starting points

## After the BPS exclusions · 17 December 2026

**The full v1 adapter read 273 of 401 handwritten composites exactly,
up from eight for stock v1. Its prose improvement depended heavily on
one writer folder.** Keep the two original models as comparison points.
The new adapters still drop short fields and can introduce digit errors
in print. No release or routing change follows from development scores.

The [training recipe](../finetune/ocr_adapter/README.md) at `71cd1bb`
used 3,044 BPS lines after the [four-sheet exclusion](BPS-GLYPH-AUDIT.md)
and 512 synthetic blanks. Small added 1,549 verified BN handwriting
lines. Full added 11,936. Each parent started fresh. We kept the same
two epochs and seed, so full also had more updates and a different
source mix. All results below are on development sets only. The
[five-set verifier](../finetune/ocr_adapter/STUDY.md) at `51a2813`
checked the training files, reports, independent weight hashes, ordered
inputs and inference settings. Both unmodified parents use the same
published snapshots and development batch order as the pilots below.

### Handwriting

BN comprises 499 lines from four writer folders, 11,850 grapheme
clusters and 919 conjuncts. Macro GER averages the four folder rates
equally. BPS comprises 401 composites and 6,591 grapheme clusters.
The handwritten [normalization](../eval/hw_score.py) keeps Bengali and
Latin digits distinct. Count every answer, including unfinished output.

| Start and training | BN exact | BN edits | BN GER | Macro GER | Conjuncts correct | BPS exact | BPS edits | BPS GER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base stock | 137 | 2,260 | 19.072% | 17.457% | 635 | 25 | 3,520 | 53.406% |
| Base small | 129 | 2,176 | 18.363% | 16.713% | 638 | 161 | 716 | 10.863% |
| Base full | 146 | 1,857 | 15.671% | 14.189% | 665 | 164 | 736 | 11.167% |
| v1 stock | 311 | 488 | 4.118% | 4.025% | 842 | 8 | 6,794 | 103.080% |
| v1 small | 301 | 493 | 4.160% | 4.037% | 844 | 265 | 247 | 3.748% |
| v1 full | 313 | 447 | 3.772% | 3.540% | 846 | 273 | 229 | 3.474% |

None returned an empty BN or BPS answer. Stock v1 hit the BPS cap
seven times. No other handwriting output reached the cap. Insertions
can raise the error rate above 100%. Stock base and v1 gave 162 and
295 BPS responses with [low character overlap](OCR-ADAPTER-TRIALS.md).
Both base adapters had two and both v1 adapters had zero. Overlap alone
cannot verify an answer.

Compared with its parent, full v1 fixed 21 entire BN lines and lost 19.
Its changes in edit count by writer were 0, −39, −3 and +1. Excluding
the largest contributor leaves two fewer edits over the remaining 9,783
graphemes. The paired folder-bootstrap interval for the pooled change
was −1.186 to +0.022 percentage points. Full base had 60, 54, 37 and
252 fewer edits, with a pooled interval of −5.920 to −1.252 points.
These are descriptive sensitivities. The [paired sampler](../finetune/ocr_adapter/score.py)
drew four folders jointly with replacement 2,000 times, seed 1217.
Four folders cannot establish population-level improvement.

### Shared wording

Every row uses the same three groups, including stock models. The groups
count exact [normalized](../eval/gcer.py) full lines in either training
manifest. The columns show edits with their reference grapheme totals.
The 445 lines in neither pool have 444 distinct strings. A five-word
passage can still recur under different line breaks. Prior exposure in
the original snapshots is unknown. In particular, v1 inherits historical
handwriting training and the [source audit](BN-CROP-AUDIT.md) applies
to its descendants.

| Start and training | Small pool, 23 lines / 486 | Only full, 31 / 614 | Neither, 445 / 10,750 |
| --- | ---: | ---: | ---: |
| Base stock | 94 | 73 | 2,093 |
| Base small | 88 | 56 | 2,032 |
| Base full | 78 | 42 | 1,737 |
| v1 stock | 10 | 25 | 453 |
| v1 small | 9 | 11 | 473 |
| v1 full | 19 | 8 | 420 |

### Print and blank paper

The 128 printed development lines contain 2,596 graphemes. A changed
digit sequence includes script substitutions. The decimal-value check
ignores script but preserves order and leading zeros. The 96 paper
images come from the same generator as training blanks. Include the
[matched field experiment](OCR-FIELD-CONTRAST.md) when interpreting
the high blank abstention rates.

| Start and training | Print exact | Print edits | Changed digits | Changed decimal values | Nonempty paper | Paper caps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base stock | 113 | 17 | 14 | 14 | 96 | 15 |
| Base small | 105 | 59 | 20 | 20 | 0 | 0 |
| Base full | 105 | 41 | 23 | 23 | 0 | 0 |
| v1 stock | 96 | 50 | 16 | 15 | 96 | 0 |
| v1 small | 93 | 52 | 21 | 21 | 0 | 0 |
| v1 full | 91 | 58 | 20 | 20 | 0 | 0 |

No printed response was empty or capped. On blank paper, 44 stock
base and 91 stock v1 responses contained letters or numbers. Abstention
improved at the cost of some short positive entries. Full v1 omitted
seven of 48 small fields on the separate matched controls.

### Training and runtime evidence

Small used 5,105 examples and 1,278 updates. Full used 15,492 examples
and 3,874 updates. Supervised tokens per epoch were 91,230 and 354,671,
including 512 EOS-only answers. Rank 16 updates affected text attention
only, with 2,506,752 trainable FP32 parameters. Use AdamW with a
30-step warmup, cosine decay from a peak of 0.0002, batch eight and
seed 1217. Each row uses the final checkpoint. Development loss is
mean negative log likelihood per supervised token, in epoch order.

| Adapter | Seconds | Images/s | Peak allocated / reserved MiB | BN loss | BPS loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base small | 307.86 | 33.16 | 10,540 / 23,246 | 0.45205 → 0.43197 | 0.42570 → 0.36929 |
| Base full | 1,160.14 | 26.71 | 10,869 / 19,208 | 0.38827 → 0.37373 | 0.43232 → 0.36432 |
| v1 small | 354.42 | 28.81 | 10,540 / 23,204 | 0.14098 → 0.14435 | 0.15631 → 0.14590 |
| v1 full | 1,374.18 | 22.55 | 10,869 / 19,060 | 0.13784 → 0.14097 | 0.16186 → 0.14052 |

Training time includes validation and saving. Inference used the
[pinned stack](../docs/OCR-BENCH.md), one L40S per run, `OCR:`,
seed 42, BF16, greedy decoding, ordinary cache, batch eight, 256 new
tokens. Inference figures exclude startup and the first warmup batch.
Both GPUs were used on the shared host. Base and v1 used different
devices for BN, BPS, print and paper. The stock base used the v1
card for the separate matched-field run. These single runs describe
workload costs, with no controlled
speed comparison across parents.

| Start and training | BN lines/s | BPS lines/s | Print lines/s | Inference peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| Base stock | 16.96 | 20.58 | 24.99 | 2,464 / 4,080 |
| Base small | 18.17 | 21.65 | 24.73 | 2,465 / 4,100 |
| Base full | 16.88 | 21.41 | 25.00 | 2,465 / 4,100 |
| v1 stock | 16.30 | 13.03 | 24.61 | 2,500 / 4,274 |
| v1 small | 16.46 | 19.00 | 23.46 | 2,501 / 4,294 |
| v1 full | 16.55 | 20.12 | 23.72 | 2,501 / 4,294 |

| Adapter | SHA-256 checked independently on GPU-1 |
| --- | --- |
| Base small | `b67f2c3bbb2ea344b00344b8b9e259bf6fe718d2f21f17fcb27e31a6c4defb81` |
| Base full | `21cb01582cfd7b50526fe9c175cd8a0f698ad743cea2ccc283ab3ae619973378` |
| v1 small | `d487585560401d31e108bc1fd73f58129b26d780791d4dc66fc31b565f4f6c78` |
| v1 full | `ea8e187ff83c729d631b3a6c0682364d77fd76e2f6a1c39ad0268f9c1521eeeb` |

Exit the disposable merged process to return to the original parent.
Both parents and these adapters remain offline under the
[model policy](../docs/MODEL-OPERATIONS.md).

## Before the BPS exclusions

The [BN audit](BN-CROP-AUDIT.md) found misplaced pixels in a historical
mix. Before the [BPS audit](BPS-GLYPH-AUDIT.md), we ran the same small
recipe from each parent on the corrected BN subset. Retain these runs
for diagnosis. They still used all 3,097 BPS training composites.
The [paired recipe](../finetune/ocr_adapter/README.md) at `866f1eb`
used 1,549 verified BN lines, 512 synthetic blanks, 5,158 examples in
total and 1,290 optimizer steps. The two original models were evaluated
again on the exact same input order and batches.

| Parent or pilot | BN exact / 499 | BN grapheme edits / 11,850 | BPS exact / 401 | BPS grapheme edits / 6,591 | Printed exact / 128 | Changed digit sequence / 128 | Nonempty on blank / 96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 137 | 2,260 | 25 | 3,520 | 113 | 14 | 96 |
| Base + pilot | 140 | 2,073 | 166 | 703 | 107 | 19 | 0 |
| v1 | 311 | 488 | 8 | 6,794 | 96 | 16 | 96 |
| v1 + pilot | 308 | 709 | 272 | 239 | 93 | 19 | 0 |

One v1 pilot output consumed the 256-token cap and caused 252 of the
709 grapheme edits on BN. The table keeps it in full. Stock v1 had
seven capped BPS outputs. The printed base had 15 capped answers on
paper. Neither pilot blanked a BN, BPS or longer printed line, but both
missed short text in the [matched field comparison](OCR-FIELD-CONTRAST.md).

Comparing v1 to a retrospective slice of an older 608-image run would
change the baseline. The same 499 images then had 313 exact readings
and 490 edits. Rebatching them directly changed 13 normalized answers
to produce 311 exact and 488 edits. The independent
[scheduling study](BN-GPU-SCHEDULING.md) reproduced the latter result.

| Pilot | Training seconds | Examples/s | Peak allocated / reserved MiB | Adapter SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Base | 305.66 | 33.75 | 10,549 / 22,670 | `537b97d4d1386597fdf260b9c9e9cf1b934e6ccdcf59a48f6bfda499178f2bb3` |
| v1 | 358.62 | 28.77 | 10,548 / 21,888 | `1fa72b26be64721117555c9b3af3505df9f736223abc8776e0debdb9ff23ee8e` |

The next intermediate set of 3,065 BPS lines still contained a
worksheet misfiled as a glyph. It served only for training performance
checks at `8a296d9` and `55e57d0`. Exclude these artifacts from model
selection.
