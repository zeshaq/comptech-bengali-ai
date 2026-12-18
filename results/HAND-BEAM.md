# Handwriting recognition with a fixed character prior

On **564 lines with less familiar wording**, searching alternative
character paths reduced the ensemble's grapheme error rate from 11.62%
to 9.44%. A character four-gram learned from the fitting labels brought
it to **8.65%**. Errors on numbers persisted. Only 44 of 75 digit
sequences were exact after adding the prior, compared with 46 without
it. Keep all three readouts separate. This is research on known line
boundaries, with no document-level or service claim.

## Scope and decision

Use the [frozen comparison](../finetune/hand_lines/DECODE.md) on the
three [logical-order models](HAND-LINES.md). The
[source record](../finetune/hand_lines/DATA.md) covers BN-HTRd v4
by Md Ataur Rahman et al. under CC BY 4.0, preprocessing and the
internal training split. Exactly 11,234 fitting rows supplied 474,874
training tokens. No external partition or held text entered the prior.
The same eight held writer folders yielded all 702 diagnostic lines.
The nested 564 exclude shared five-word windows and complete shorter
phrases. The line containing an unseen code point remains in scope.

Use per-frame probabilities averaged across seeds. For each individual
model and the ensemble compare greedy collapse, width-16 CTC prefix
search and the same search with the fixed four-gram on extensions.
No dictionary or postprocessing changes. Retain all whitespace before
separately applying the original handwriting normalizer once per side.
All comparisons below refer to the normalized score unless labeled
literal. Normalization can mask a transcription error.

| Metric on 564 lines | Greedy | Beam | Beam with prior |
| --- | ---: | ---: | ---: |
| Grapheme edits / 16,452 | 1,912 | 1,553 | 1,423 |
| Code point edits / 26,054 | 2,263 | 1,982 | 1,890 |
| Word edits / 4,176 | 1,131 | 927 | 830 |
| Exact after normalization | 106 | 152 | 182 |
| Literal exact | 101 | 40 | 175 |
| Aligned correct conjuncts / 1,226 | 973 | 988 | 1,044 |
| Exact digit sequences / 75 | 44 | 46 | 44 |
| Digit values right, ignoring script / 75 | 57 | 63 | 60 |
| Invented digits on 489 other lines | 3 | 2 | 1 |

The primary beam change was **−2.182 percentage points** with a
paired 95% interval of −3.183 to −1.309. It improved 215 lines by edit
count and worsened 29. It gained 52 normalized exact lines, lost six
and increased conjunct hits by 21 while losing six. Every writer
folder improved, one accounting for 196 of 359 fewer edits. Exact
digit sequences had three gains and one loss.

The prior reduced error another 0.790 points (−1.410 to −0.136).
It improved 162 lines and worsened 84, gaining 46 whole lines and
losing 16. It gained 63 conjuncts and lost seven, and gained one digit
sequence while losing three. Two folders regressed by nine and six
edits. Intervals enumerate all 8⁸ draws of eight writer folders jointly
across models. One draw has no digit references and is excluded from
that metric only. This describes variation in a small set of folders.

### Literal spacing

An additional diagnostic found adjacent spaces on 14, 375 and zero
lines respectively, or 16, 445 and zero across all 702. For beam alone
108 of the 112 normalized successes without literal agreement in the
primary subset differ only in whitespace. Trimming outer whitespace
leaves 40 literal matches. Collapsing internal spaces yields 148.
Neither change was applied to a reported reading. A normalized gain
alone would hide the beam's substantial spacing regression.

## Comparators and overlap

The pooled individual greedy rate was 10.79%. Averaging probabilities
and staying greedy worsened it by 0.83 points (−0.43 to 1.55). The
ensemble with the prior beat pooled individual greedy by 2.14 points
(−3.40 to −0.92). The same 564 lines occur at every seed. Each row
below gives greedy → beam → beam with prior.

| Model | Grapheme edits | Exact lines | Correct conjuncts | Exact digits | Values | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1217 | 1,780 → 1,775 → 1,618 | 129 → 128 → 147 | 969 → 969 → 1,000 | 44 → 44 → 43 | 60 → 60 → 59 | 8 → 8 → 6 |
| 1218 | 1,750 → 1,742 → 1,599 | 131 → 134 → 155 | 952 → 954 → 981 | 43 → 43 → 44 | 62 → 62 → 60 | 3 → 3 → 3 |
| 1219 | 1,795 → 1,787 → 1,633 | 135 → 134 → 156 | 963 → 964 → 986 | 51 → 51 → 49 | 69 → 69 → 67 | 6 → 6 → 4 |

On the complementary 138 lines, ensemble errors fell 218 → 188 → 147
of 3,501 graphemes and exact lines rose 68 → 82 → 94. Across all 702
the counts were 2,130 → 1,741 → 1,570 of 19,953 and 174 → 234 → 276
exact. All-line individual grapheme edits were 2,001 → 1,995 → 1,796,
1,960 → 1,951 → 1,787 and 1,988 → 1,976 → 1,793. Some of the remaining
138 contain known phrases. Keep the two denominators distinct.

## Measured cost and verification

The three offline L40S runs used 24 batches each, at most 32 lines at
a time. Loading took 1.96–1.99 seconds per model, input preparation
0.032 seconds and warmup 0.273–0.280. The FP32 forward, checks,
greedy copy and collapse took 0.372–0.373 seconds per model, p95 batch
21.51–21.56 ms. Additional logits copy took 35.5–37.6 ms per model.
Peak allocated and reserved bytes were 469,605,376 and 1,260,388,352.
The nine array files occupied 244,570,752 bytes. Saving, host transfer
and offline decoding are separate. All three greedy outputs exactly
matched their previous runs.

Fitting the prior took 0.902 seconds on CPU. The Python searches for
all 12 paths took 69.81 seconds. See the [matched CPU timing study](HAND-BEAM-TIMING.md)
for the cost of preserving those paths with a compiled implementation.
A separate C++ implementation reproduced all 5,616 beam winners. A
second scorer verified the 30 paired comparisons and 300 intervals.
See [inference verification](../eval/line_decode.py) and the
[paired scorer](../eval/line_decisions.py).

| Private artifact | SHA-256 |
| --- | --- |
| Original model lock | `2e76ae432db648b53bbfbbdd34331f650c5787f124492c2a27f6077b8c1a0d01` |
| All paths | `0efbfebda72b6eb2f52ada257f3c9a29c512289471a7a0f8fdd5961e3fd7a7ab` |
| Aggregate | `d0996c69f44e8f89285b6b1dedaa6b8ff23b172953c2497f3b91fb28bad6c684` |
