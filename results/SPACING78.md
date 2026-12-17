# Comparing nearby gaps in printed text

**Keep the existing control.** Relative recovered 270 ordinary partitions
and disrupted 117, a net gain of 153 out of 4,096. It still joined
six pairs of codes that every reader had separated and read correctly.
Five other joins disappeared. The extra join on balance fails a
[prespecified safeguard](../finetune/printed_words/SPACING78.md).
The interval for the change in joins includes zero. The safeguard
used the observed count. No other head was eligible for advancement.

## What changed

We trained four word boundary classifiers on the same 75,658 presentations
per epoch. The new Varied control reproduced the [earlier fit](PRINT-SPACING59-RESULTS.md)
down to its loss history and tensor bytes. Relative learned eight
additional gap comparisons. Focus increased the weight of difficult
decisions within each line. Both combined the changes. All four used
the same frozen visual features and the same three recognizers. The
[training record](../finetune/printed_words/SPACING78-RUN.md) gives
the optimizer, code, model digests and reproduction commands.

The [new development panel](../finetune/printed_words/PANEL78.md)
has 256 invented sources. Each supplies sixteen ordinary bands, four
bands containing codes and one plain or ruled blank. The caller supplies
the locations. Each ordinary row below covers 1,024 distinct bands.
The two ways of grouping the same lines overlap. An exact partition
requires every intended space, no extra cut and all boxes matched in
order at intersection over union of at least 0.50, ignoring the text.

| Exact partitions | Varied | Relative | Focus | Both |
| --- | ---: | ---: | ---: | ---: |
| All ordinary / 4,096 | 3,135 | 3,288 | 3,300 | 3,280 |
| Compact | 912 | 955 | 943 | 942 |
| Middle | 856 | 889 | 896 | 882 |
| Narrow | 617 | 658 | 668 | 668 |
| Uneven | 750 | 786 | 793 | 788 |
| Bengali | 980 | 995 | 995 | 1,004 |
| English | 607 | 682 | 707 | 664 |
| Mixed | 771 | 798 | 783 | 810 |
| Amount | 777 | 813 | 815 | 802 |
| Code bands / 1,024 | 958 | 958 | 956 | 968 |
| Six supplied bands / 4,096 maps | 1,441 | 1,728 | 1,755 | 1,667 |

On ordinary lines Relative removed 381 false cuts and added 213.
It found 102 missed spaces and overlooked 86 others. On code lines
25 partitions improved and 25 regressed. Six new single-code splits
offset six repairs. Both improved aggregate splits and joins but
still merged three previously correct pairs. Treat the distinction
between a tracked number and adjacent codes as a property of these
invented labels. A reader may have insufficient visual evidence.

| Geometry across distinct bands | Varied | Relative | Focus | Both |
| --- | ---: | ---: | ---: | ---: |
| Missed spaces / 16,384 | 537 | 522 | 503 | 500 |
| Extra cuts | 851 | 683 | 627 | 684 |
| Single codes split / 512 | 11 | 11 | 11 | 8 |
| Single codes isolated / 512 | 488 | 490 | 485 | 493 |
| Pairs joined / 512 | 16 | 17 | 17 | 13 |
| Pairs with a split / 512 | 2 | 2 | 1 | 0 |
| Pairs with both codes isolated / 512 | 485 | 483 | 482 | 489 |
| Code ink joined to flank / 1,024 | 25 | 25 | 30 | 21 |
| Ordinary numeric words split / 1,536 | 56 | 44 | 52 | 31 |
| Ordinary numeric words joined / 1,536 | 77 | 74 | 71 | 71 |
| Ordinary numeric words isolated / 1,536 | 1,417 | 1,435 | 1,428 | 1,445 |

## Reading and placement

The following counts pool three readers. A match uses the same
text-independent box assignment and exact NFC text. Literal and NFC
counts agreed throughout. Isolation additionally requires a unique
contact with the reference ink and no contact with any other word.
A page requires every matched word correct, in order, with no extras.
The [review study](REVIEW81.md) also checks partitions and numeric
isolation for automated page credit. The 4,096 page maps reuse
each positive band four times and each blank sixteen times.

| Measure | Varied | Relative | Focus | Both |
| --- | ---: | ---: | ---: | ---: |
| Correct placed words / 258,048 | 236,196 | 238,236 | 239,008 | 238,588 |
| Complete readings / 12,288 | 3,733 | 4,468 | 4,647 | 4,410 |
| Complete pages at seed 1217 / 4,096 | 1,229 | 1,481 | 1,539 | 1,451 |
| Complete pages at seed 1218 / 4,096 | 1,228 | 1,464 | 1,534 | 1,454 |
| Complete pages at seed 1219 / 4,096 | 1,276 | 1,523 | 1,574 | 1,505 |
| Correct words before reuse / 64,512 | 59,049 | 59,559 | 59,752 | 59,647 |
| Correct and isolated / 64,512 | 59,043 | 59,553 | 59,743 | 59,644 |
| Wrong matched words | 3,417 | 3,021 | 2,996 | 3,095 |
| Missed words | 2,046 | 1,932 | 1,764 | 1,770 |
| Extra outputs | 2,988 | 2,415 | 2,136 | 2,322 |
| Exact isolated single codes / 1,536 | 1,373 | 1,373 | 1,363 | 1,379 |
| Exact isolated pairs / 1,536 | 1,455 | 1,449 | 1,446 | 1,467 |
| Outputs scoring ≥0.99 | 63,223 | 62,752 | 62,680 | 62,858 |
| Wrong or extra at ≥0.99 | 5,519 | 4,544 | 4,254 | 4,544 |

All 128 plain and 128 ruled blanks stayed empty. Across the 9,216
numeric word readings, exact digit sequences and script-insensitive
values had the same counts. They were 8,674, 8,730, 8,691 and 8,776
in column order. Of 3,012 with an initial zero, the corresponding
correct counts were 2,796, 2,776, 2,781 and 2,833. Relative dropped
exactly one initial zero with the other digits intact nine times,
three in ASCII and six in Bengali integers. The other heads had no
such cases. These measures still charge missing digits.

| Correct whole words | Denominator | Varied | Relative | Focus | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 4,608 | 4,316 | 4,307 | 4,294 | 4,343 |
| Compound | 9,216 | 8,695 | 8,699 | 8,722 | 8,732 |
| Heading | 15,360 | 14,814 | 14,769 | 14,883 | 14,877 |
| Item | 15,360 | 13,953 | 14,118 | 14,178 | 14,112 |
| Modifier | 15,360 | 13,175 | 13,517 | 13,546 | 13,406 |
| Stock ID | 1,536 | 1,183 | 1,227 | 1,198 | 1,246 |
| ASCII integer | 768 | 732 | 738 | 741 | 744 |
| Bengali integer | 768 | 708 | 705 | 708 | 711 |
| ASCII price | 768 | 753 | 741 | 759 | 744 |
| Bengali price | 768 | 720 | 738 | 723 | 732 |

## Paired changes

The primary gain was 3.74 percentage points. Across the 256 source
groups 114 improved, 45 got worse and 97 tied. Each cell shows a
change in percentage points with a paired 95% interval. We drew
2,000 sets of 256 whole groups in sorted digest order using NumPy
PCG64 seed 7801 and linear percentiles. We kept all spacing variants,
maps and readers together. An increase in joins is harmful. The
interaction is Both minus Focus minus Relative plus Varied. Shared
benefits limit the additional gain from combining the two changes.

| Later minus earlier | Ordinary exact | Pairs joined | Placed correct | Pages exact |
| --- | ---: | ---: | ---: | ---: |
| Relative − Varied | +3.74 [2.47, 4.98] | +0.20 [−0.98, 1.56] | +0.79 [0.41, 1.20] | +5.98 [3.32, 8.82] |
| Focus − Varied | +4.03 [2.88, 5.25] | +0.20 [−0.98, 1.37] | +1.09 [0.75, 1.44] | +7.44 [4.58, 10.29] |
| Both − Varied | +3.54 [2.34, 4.76] | −0.59 [−1.95, 0.78] | +0.93 [0.57, 1.28] | +5.51 [2.71, 8.50] |
| Both − Relative | −0.20 [−1.29, 0.83] | −0.78 [−1.76, 0.20] | +0.14 [−0.23, 0.47] | −0.47 [−2.91, 1.77] |
| Both − Focus | −0.49 [−1.64, 0.76] | −0.78 [−1.95, 0.20] | −0.16 [−0.52, 0.20] | −1.93 [−4.69, 0.77] |
| Interaction | −4.22 [−5.79, −2.73] | −0.98 [−2.54, 0.39] | −0.95 [−1.46, −0.48] | −7.91 [−11.41, −4.52] |

Below, movement in geometry counts distinct gaps or pairs. Movement
in word readings counts each reader once per band. Each newly joined
pair was previously read correctly at all three seeds. With identical
boxes, no original text changed, although the raw scores often did.

| Comparison | Missed spaces new / fixed | False cuts new / fixed | Joins new / fixed | Correct words gained / lost | Scores changed / same box | Pages gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Relative − Varied | 98 / 113 | 227 / 395 | 6 / 5 | 1,385 / 875 | 3,989 / 61,764 | 1,197 / 462 |
| Focus − Varied | 79 / 113 | 170 / 394 | 5 / 4 | 1,398 / 695 | 3,685 / 62,016 | 1,316 / 402 |
| Both − Varied | 95 / 132 | 226 / 393 | 3 / 6 | 1,449 / 851 | 4,184 / 61,743 | 1,262 / 585 |
| Both − Relative | 98 / 120 | 290 / 289 | 3 / 7 | 1,107 / 1,019 | 2,539 / 61,770 | 736 / 794 |
| Both − Focus | 103 / 106 | 272 / 215 | 3 / 7 | 974 / 1,079 | 3,436 / 62,037 | 758 / 995 |

## Verification and limits

The three L40S runs used 168 batches of 32 bands each. The timed
loops took 48.263, 48.311 and 48.244 seconds for all four heads per
reader, with at most 358.43 MiB allocated and 1,816 MiB reserved.
Every reader saw the same 103,773 gap candidates. An independent
implementation checked all 34 rates, five contrasts and the interaction
against the [main scorer](../eval/print_spacing78_metrics.py).
All 3,889 aggregate comparisons passed.

| Private evidence | SHA-256 |
| --- | --- |
| Host receipt 1217 | `ecfbbd90ed69bee95867965680dba16adefc9f2b35cbaa97214ba194cb61aa16` |
| Host receipt 1218 | `ee8d3a519c0967ad9b52e1cc158d27235ce0a2371184e5123529372522080bf1` |
| Host receipt 1219 | `4d407b6a9e32e2256a71c51ce8e55d24388470ff6df35d6285ca86b8a055f749` |
| Aggregate | `dfc87ac881b3ff979cc3babcd78b85aec74083f856af8966a973c2c24d458021` |
| Independent checker | `1fe6360db58db6ca2488a343c146ddd29987107e686c5ebe453898a35db3e5ff` |
| Independent aggregate | `06c034f6a227846707c0bb23af147488a03f784a014f9b7afb6fd9da31a9dff5` |

One matched boundary training seed limits generalization. These pages
have known line locations and share template vocabulary. Relative's
92.32% correct placements and 36.36% complete page readings fall well
short of the [proposed pilot](../docs/ACCEPTANCE.md). Preserve the
original heads and keep all results offline. No tuning or selection
uses this panel.
