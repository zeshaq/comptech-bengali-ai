# Keeping learned handwriting crops within the original width budget

**Retain the width check for a fresh comparison.** Applying an edge
correction only when it fit the original padded width saved **53
grapheme edits on 1,405 lines** compared with unchanged margins.
It preserved the original support at every width limit tested.
It gave back five of the 58 edits saved by unrestricted correction.
The readers and detector saw these pages during training. The result
cannot establish a gain on an unfamiliar writer or a real service.

The [rule](../finetune/hand_lines/GUARD97.md) compares the two
rectangles before requesting a reading. It uses the learned rectangle
when it fits the original width class or a smaller one. Otherwise it
uses the original. If only the correction fits, use it. If neither
fits, preserve the original box and mark the line unsupported. This
is a geometric decision. A caller would need only one reading.

## What changed in the training replay?

The [older archive](MARGINS79.md) supplies three existing handwriting
models, the unchanged beam with a character prior and every original
crop in order. We used the 80 pages in ranks 41–60 of BN-HTRd v4
training material by Md Ataur Rahman et al. under CC BY 4.0.
See [attribution and preparation](../finetune/hand_lines/MARGINS79-DATA.md).
The comparison reuses the same 1,405 linked lines and 75 completely
linked pages. Five annotations have no transcription link.
No Desktop pages were reopened.

| Measure | Base | Learned | Guard |
| --- | ---: | ---: | ---: |
| Grapheme edits / 37,898 | 282 | 224 | 229 |
| Word edits / 9,617 | 182 | 118 | 122 |
| Code point edits / 60,169 | 369 | 299 | 307 |
| Normalized exact lines / 1,405 | 1,270 | 1,332 | 1,328 |
| Literal lines / 1,405 | 1,256 | 1,321 | 1,316 |
| Correct conjuncts / 2,955 | 2,932 | 2,938 | 2,937 |
| Correct digit sequences / 217 | 213 | 215 | 215 |
| Correct digit values / 217 | 213 | 215 | 215 |
| Invented digits / 1,188 | 1 | 1 | 1 |
| Page grapheme edits / 36,599 | 206 | 139 | 142 |
| Normalized exact pages / 75 | 24 | 42 | 40 |
| Literal pages / 75 | 22 | 39 | 38 |

All three routes matched 1,409 annotations at IoU ≥ 0.50 and
1,406 at 0.75. All covered 79 complete pages in order at the
lower threshold. Keep the original assignment for all linked
line scores. For pages include every detector output in order,
including extras. Guard changed the raw digit sequence on three
linked lines. Two became correct and none lost exact digit credit.
One line without a digit still received one. There was no change
restricted to the digit script.

| Difference | Saved edits | Error rate change in points | Paired 95% limits | Better / tied / worse | Exact gained / lost | Literal gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guard − Base, lines | 53 | −0.140 | −0.234 to −0.062 | 81 / 1,299 / 25 | 71 / 13 | 75 / 15 |
| Learned − Base, lines | 58 | −0.153 | −0.251 to −0.071 | 85 / 1,295 / 25 | 75 / 13 | 80 / 15 |
| Guard − Learned, lines | −5 | +0.013 | +0.003 to +0.027 | 0 / 1,401 / 4 | 0 / 4 | 0 / 5 |
| Guard − Base, pages | 64 | −0.175 | −0.259 to −0.098 | 36 / 33 / 6 | 17 / 1 | 17 / 1 |
| Learned − Base, pages | 67 | −0.183 | −0.268 to −0.107 | 36 / 34 / 5 | 19 / 1 | 18 / 1 |
| Guard − Learned, pages | −3 | +0.008 | 0 to +0.019 | 0 / 72 / 3 | 0 / 2 | 0 / 1 |

The first comparison is primary. Each paired interval resamples
the 20 whole folders 5,000 times with replacement and pools the
numerators and denominators within a draw. PCG64 seed 7901 and
linear percentiles reproduce the earlier uncertainty calculation.

## Coverage and workload

The two boxes shared a width class on 1,365 proposals. The correction
reduced the class on 12 proposals and increased it on 33. Guard
kept the original rectangle for those 33 and used the learned one
for the other 1,377. Twenty pages used a mixture. The largest class
needed was 1,280, so coverage at the actual limit was unchanged.
The tighter limits below are stress tests. The original page
transfer experiment remains closed.

| Maximum padded width | Supported Base | Learned gained / lost | Guard gained / lost | Extra columns from newly covered Guard rows | Guard savings on common rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 461 | 7 / 9 | 7 / 0 | 3,584 | 0 |
| 768 | 1,214 | 5 / 13 | 5 / 0 | 3,840 | 1,792 |
| 1,024 | 1,393 | 0 / 11 | 0 / 0 | 0 | 3,072 |
| 1,280 | 1,410 | 0 / 0 | 0 / 0 | 0 | 3,072 |
| 1,536 | 1,410 | 0 / 0 | 0 / 0 | 0 | 3,072 |

| Cost per reader, no deduplication | Base | Learned | Guard |
| --- | ---: | ---: | ---: |
| Items at 512 / 768 / 1,024 / 1,280 / 1,536 | 461 / 753 / 179 / 17 / 0 | 459 / 747 / 176 / 28 / 0 | 468 / 751 / 174 / 17 / 0 |
| Natural columns | 801,885 | 806,193 | 805,238 |
| Padded columns, original tail sizes | 1,019,392 | 1,024,768 | 1,016,320 |
| CTC frames | 254,848 | 256,192 | 254,080 |
| Batches of at most 32 | 46 | 46 | 46 |
| Columns with all tails filled to 32 | 1,073,152 | 1,073,152 | 1,073,152 |

Four partial batches contain 66 rows on each route. Guard has 20,
15, 14 and 17 in its partial batches, in increasing order of width.
Guard's 0.30% reduction in padded columns disappears under full
batch padding. Natural columns increased by 3,353. These are
workload calculations. They do not include the cost of edge
prediction or measure GPU latency. The original observations keep
their archived batches. Rebatching requires a new parity check.

## Verification

The [runner](../eval/hand_guard97.py) at `a0943ea` checks the
[study 79 archive](../finetune/hand_lines/MARGINS79-RUN.md).
Only the selected image digests unlock geometry records. The first
call writes the ordered decisions privately. The second call binds
every slot to its raster, replays the choices, then joins the linked
training references. The archived Base and Learned outcomes,
paired changes and geometry were identical. The historical loader
requires a real slot for each crop because every archived crop is
supported. Test unsupported inputs separately before reusing the
policy on another archive.

```sh
python -B -m eval.hand_guard97 "$LAB" --source "$SOURCE"
python -B -m eval.hand_guard97 "$LAB" --source "$SOURCE" --pin "$RECEIPT"
```

Independent width arithmetic matched all 1,410 choices and workload
counters. Additional checks covered all 36 width pairs at all five
ceilings, 4,614 half-width cases and 13 batch-size cases.
A separate reconstruction with its own segmentation, alignment,
geometry matching and folder resampling matched all 15,792 recorded
values exactly. It shared the original vocabulary and authorized
reference loader. All predeclared research checks passed against
Base. The Guard retained four fewer correct lines than Learned.
Require a separate comparison on eligible independent pages before
considering an operational change.

| Evidence | SHA-256 |
| --- | --- |
| Analysis source | `20de05b857581077eec7d6c5ddf247866db73eb58f20ae37ddd1fbda786420a8` |
| Ordered choices | `637207ecd3fd09fc1c4afba1dc20d6ce1fad16b54d84c040146e601257982d02` |
| Sealed receipt | `9f250bd787d0faea68285b22b7194aa0f3358562c6216e2c60466493c45873a6` |
| Aggregate outcome | `44ee1543d8f25a34773908400b419ad10f759256754d60c3a41f1d5129d47863` |
| Independent geometry | `d9c947352534f944ede88bd4faf6446be564ffb316c6443aac0f685fb3c86c66` |
| Independent outcome | `0d97873af6a4dc6d61a467b85f9295a9426143e0fe89e1d2a59accae068c64d8` |
