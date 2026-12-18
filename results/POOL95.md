# Can handwriting readers agree on the line while disagreeing on character timing?

**Keep the existing decoder.** On 564 less familiar lines, scoring
whole strings with three readers reduced grapheme edits from 1,358
to 1,316. The error rate fell from 8.254% to 7.999%. The paired 95%
interval for the change was **−0.400 to +0.022 percentage points**.
It includes zero. The method also lost five net correct conjuncts.
Both results fail the [advance criteria](../finetune/hand_lines/POOL95.md).

This is a repeated diagnostic on the [internal split](../finetune/hand_lines/DATA.md)
of BN-HTRd v4 training material by Md Ataur Rahman et al. (CC BY 4.0).
It uses cached [Both emissions](HAND-VARIATION.md) and the fixed
[character prior](../finetune/hand_lines/PRIOR80.md). All eight
held-out folders are represented, including the line with an unseen
character. No new fitting, GPU time, external API or user pages were
used for this comparison.

## Which part helped?

The original search retained sixteen candidate strings from the
frame-by-frame probability average. For each candidate, Frame sums
over all valid alignments to the average. Sequence lets each reader
align the candidate separately and averages the three log likelihoods.
Each method adds the same prior once. Both can use either the first
16 or an expanded set that includes each reader's own best 16.
The original search and candidate generation remain approximate.

| Method on the 564 lines | Grapheme edits | Exact lines | Literal lines | Word edits | Code point edits | Correct conjuncts | Digit strings | Digit values | Inventions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Denominator | 16,452 | 564 | 564 | 4,176 | 26,054 | 1,226 | 75 | 75 | 489 |
| Original | 1,358 | 191 | 183 | 797 | 1,816 | 1,032 | 46 | 62 | 2 |
| Frame16 | 1,355 | 192 | 184 | 796 | 1,815 | 1,033 | 46 | 62 | 2 |
| Frame | 1,355 | 192 | 184 | 796 | 1,815 | 1,033 | 46 | 62 | 2 |
| Sequence16 | 1,320 | 204 | 196 | 779 | 1,779 | 1,023 | 47 | 63 | 2 |
| Sequence | 1,316 | 204 | 196 | 781 | 1,789 | 1,027 | 48 | 64 | 2 |

Sequence changed 217 paths and 211 normalized lines. It improved
93 lines by grapheme edits, tied on 412 and worsened 59. It gained
25 normalized exact lines and lost 12. It recovered 15 conjuncts
and lost 20. Two digit strings improved, with no losses in script
or value. Two lines still had invented digits. One line was empty under
every method.

The difference between Frame and Sequence on the original set
accounts for 35 fewer edits. Expanding the set saved four more for
Sequence, with one exact line gained and one lost. Frame never chose
an added candidate.

| Paired change on the 564 lines | Edits | Percentage points | 95% limits |
| --- | ---: | ---: | ---: |
| Frame16 or Frame − Original | −3 | −0.018 | −0.118 to +0.028 |
| Sequence16 − Original | −38 | −0.231 | −0.371 to +0.074 |
| Sequence − Original | −42 | −0.255 | −0.400 to +0.022 |
| Frame − Frame16 | 0 | 0 | 0 to 0 |
| Sequence − Sequence16 | −4 | −0.024 | −0.091 to +0.015 |
| Sequence16 − Frame16 | −35 | −0.213 | −0.335 to +0.101 |
| Sequence − Frame | −39 | −0.237 | −0.360 to +0.038 |

Six folders improved on the primary comparison and two worsened.
The 95% limits use all 16,777,216 ordered draws of eight folders
with replacement and nearest ranks. A draw missing digit references
is omitted only from the affected ratios. On the complementary 138
lines Sequence cost two edits (127 to 129 out of 3,501) and one
exact line (95 to 94). Over all 702 lines it saved 40 edits
(1,485 to 1,445 out of 19,953), a change of −0.2005 points with
limits −0.354 to +0.099. Exact lines rose from 286 to 298.

## What did the larger list make possible?

On the primary subset, the pool grew from 9,024 to 29,898 raw
candidates. Normalized exact readings were available for 266 lines
in the first pool and 314 in the larger one. Sequence used an added
candidate 43 times, **choosing an exact answer on only one of the
48 newly solvable lines**. It missed 110 available exact answers in
all. A selector given the references could have reduced the minimum
edit sum from 1,058 to 898. Those minima describe remaining search
and selection errors and earn no recognition credit. Across all
702 lines the exact answer was available for 372 and 432 respectively.

## Reproduction and checks

Use the [two-stage runner](../eval/line_pool95.py) at `f5a1f5c`,
[paired metrics](../eval/line_pool95_metrics.py) at `128d92f`,
and the native alignment kernel at `b6e5123`. Run
`python -B -m eval.line_pool95 "$LAB" --source "$SOURCE"` in a
fresh private lab with the verified studies 61 and 82 inputs. Append
`--pin "$CHOICES"` on the second call. This reruns the search without
pruning blocks, compares the sealed decisions and scores byte for
byte and only then opens the references. The baseline matched the
archive in all three populations.

The initial four-thread pass took 19.04 s including 1.52 s for
search and 12.32 s for ranking. The single-thread full scan took
23.46 s including 4.00 and 14.22 s. Peak resident sizes were
555,764 and 551,224 KiB. The private decision file was 14,006,610
bytes. These times cover cached evidence through ranking and
verification, excluding model inference and outcome scoring.
The two passes differ in search strategy and thread count.

The 36,353 distinct within-line paths included two empty strings
and 5,937 with adjacent repeats. A separate full scan reproduced
44,928 prefix scores, all prior sums and all 3,510 choices. A
second implementation using FP64 PyTorch CTC checked 145,412
likelihoods. Its maximum absolute discrepancy was below
1.43 × 10⁻¹³. The smallest winning margin exceeded 0.000715.
An independent outcome replay matched all 240 intervals, 960
rank bins, 24 contrasts and the archived controls.

| Evidence | SHA-256 |
| --- | --- |
| Source inventory | `31c45fd4c12b71f455459f6002736778b67f6e006c4ba980dc5ff65c5e90a75e` |
| First-pass receipt | `bdaed220d2258509fc8aca89995cbd706c03897397dcfc0c83393eedfd207036` |
| Anonymous decisions | `99b4600000126b0cfc6590c0b4edf41547a759553c646e188764bd8654982538` |
| Scored replay | `4ef7b072778e370c1ec24441bbf90b2867e8794bb6590c5d6c4a3d0ca58815ea` |
| Separate score reconstruction | `e74ece90992d8cb8f4ff04374efbeea9e2646cf08325c808df65ba0fe3a77b79` |
| Independent outcomes | `d48261d8e710ed11fa2a775acbded5c0e699751cacb9e4c9129c3b5c48cc009a` |
