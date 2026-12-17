# Protecting Latin words while learning mixed Bengali and ASCII numbers

**Giving Latin-bearing examples four times the relative weight prevented
35 of 41 repeated word regressions.** Across three paired fits the
unweighted controls lost 11, 13 and 17 formerly correct Latin words.
The weighted runs lost 0, 3 and 3. The 41 losses involved 19 distinct
positions, the remaining six involved three. Every loss changed one
letter into a Bengali digit. Every new fit, including all three controls, read
all 512 clean mixed-script numeric development fields exactly.

Preserving the original model’s frame distributions as well prevented
two further losses across the three runs. It also reduced accuracy on
a new set of ordinary invented Latin strings and cost 32% more fit
time. **Use Latin weighting alone as the next development comparison.**
Retain all controls. Clean fields and repeated seeds cannot establish
transfer to new fonts, layouts or photographs.

## Matched training

The [design](../finetune/printed_words/RETENTION.md) fixed the 73,728
training examples, parent, word boundaries, augmentation, order, six
epochs, 2,304 updates and final-state rule. The two changes were
normalized 4:1 CTC weighting on 9,177 Latin-bearing words and a penalty
for drifting from the parent’s frame predictions on 49,152 original
examples. The latter used an evaluation-mode copy at temperature 2.
Keep mixed training on the same 24,576 new number examples in every arm.

A second implementation verified identical reader and boundary tensor
payloads for each new control against its [original mixed fit](PRINTED-NUMERALS.md).
All 18 control epoch losses and monitoring counts matched. The three
control prediction files on ordinary lines were byte-identical to their
earlier versions. Count each original and repeated control as one seed. Every run for a seed shared its shuffle and GPU random-state digests.

## Original lines

**Primary endpoint** counts exact positioned words from the 1,053
Latin-bearing words the parent read correctly. It read 1,053 of 1,055.
Matching uses geometry alone with intersection over union of at least
0.5, then NFC text. A whole positive line needs complete ordered
agreement. Triples below follow seeds 1217, 1218 and 1219.

| Method | Retained / 1,053 | All exact words / 4,736 | Exact lines / 2,048 | Median fit s | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 1,053 | 4,700 | 2,016 | — | — |
| Control | 1,042 / 1,040 / 1,036 | 4,691 / 4,689 / 4,685 | 2,007 / 2,005 / 2,001 | 54.85 | 2,243 |
| Latin | 1,053 / 1,050 / 1,050 | 4,702 / 4,699 / 4,699 | 2,018 / 2,015 / 2,015 | 54.71 | 2,243 |
| Preserve | 1,048 / 1,048 / 1,046 | 4,697 / 4,697 / 4,695 | 2,013 / 2,013 / 2,011 | 72.39 | 2,307 |
| Both | 1,053 / 1,051 / 1,051 | 4,702 / 4,700 / 4,700 | 2,018 / 2,016 / 2,016 | 72.36 | 2,307 |

Relative to the matched control, Latin gained 11/10/14 previously
correct words, Preserve gained 6/8/10 and Both gained 11/11/15.
None introduced a new loss on that cohort versus its control. The
original replay and single-script fits each retained all 1,053 in
all seeds. Their exact word counts were 4,702/4,702/4,703 and
4,702/4,702/4,701 respectively.

All twelve new fits had 3,649 exact words among the other 3,681,
up from 3,647. Ordered digits, with or without script, matched on
1,885/1,888 reference words versus 1,883 on the parent. This line
metric ignores non-digits. All had the same geometry, with 4,730
matches and two extra regions, one containing digits. All 128 blank
lines had zero returned boxes and zero invented text.

## Fresh isolated fields

The [3,072-field diagnostic](../finetune/printed_words/RETENTION-DEV.md)
changed a slot or script in 256 groups per kind. Suppress cuts on known
single values. Every reader returned one located word on every image.
Score literal strings, preserving zeros and script. For each entry the
first triple counts exact images. The second counts the 256 groups
where **every** version was correct. Each reader sees the same groups.

| Method | Ordinary Latin / 512 | Lookalike Latin / 512 | Letter or digit in one slot / 1,024 | Number / 1,024 |
| --- | --- | --- | --- | --- |
| Parent | 469 · 229 | 474 · 232 | 837 · 134 | 842 · 124 |
| Control | 477/480/469 · 235/234/226 | 467/466/466 · 229/229/229 | 943/935/944 · 184/176/183 | 1,024 each · 256 each |
| Latin | 477/482/483 · 233/235/239 | 478/474/475 · 236/233/234 | 944/939/941 · 185/181/181 | 1,024 each · 256 each |
| Preserve | 468/466/466 · 229/227/228 | 466/467/470 · 228/228/230 | 936/935/940 · 180/178/181 | 1,024 each · 256 each |
| Both | 464/468/466 · 227/228/228 | 475/471/473 · 233/230/232 | 938/935/939 · 181/178/180 | 1,024 each · 256 each |

Change in exact images versus the matched control, in percentage
points. Each interval uses 2,000 paired resamples of whole groups with
all three seeds together. These describe this development set,
conditional on the fits. There is no multiple-comparison adjustment.

| Method | Ordinary Latin | Lookalike Latin | One changed slot | Mixed number |
| --- | ---: | ---: | ---: | ---: |
| Latin | +1.04 [0.33, 1.89] | +1.82 [0.91, 2.86] | +0.07 [−0.23, 0.36] | 0 [0, 0] |
| Preserve | −1.69 [−3.39, −0.33] | +0.26 [−0.72, 1.30] | −0.36 [−0.88, 0.13] | 0 [0, 0] |
| Both | −1.82 [−3.84, −0.13] | +1.30 [0.20, 2.47] | −0.33 [−0.88, 0.16] | 0 [0, 0] |

### What changes at an edited position?

All view counts below are exact strings out of 256. A correct slot
also requires a matching string length. A reader can recognize the
edited slot and fail elsewhere. The substitution column puts the
specified letter first, then its alternate. Both digit versions of
that condition were 256/256 on each new fit. On the parent those
counts were 221 ASCII and 219 Bengali.

| Method | Ordinary A · B | Lookalike letter · alternate | Substitution letter · alternate | Correct substitution position / 1,024 |
| --- | --- | --- | --- | ---: |
| Parent | 234 · 235 | 236 · 238 | 169 · 228 | 840 |
| Control | 239/242/235 · 238/238/234 | 233/231/231 · 234/235/235 | 192/187/195 · 239/236/237 | 947/939/945 |
| Latin | 238/241/242 · 239/241/241 | 238/234/236 · 240/240/239 | 193/192/193 · 239/235/236 | 948/944/944 |
| Preserve | 233/233/233 · 235/233/233 | 232/233/235 · 234/234/235 | 188/188/191 · 236/235/237 | 938/936/942 |
| Both | 231/234/232 · 233/234/234 | 237/235/237 · 238/236/236 | 189/187/190 · 237/236/237 | 940/937/942 |

Latin returned digits on 8/7/8 ordinary and 11/14/15 lookalike images,
versus 12/10/15 and 20/20/19 on Control. The parent had just 5 and 3.
On the substitution diagnostic, 47/46/46 designated letter slots
became digits under Latin, versus 49/49/46 on Control. No new model
changed a decimal target slot to an ASCII letter. The remaining risk
is concentrated in letter-bearing codes.

The parent was exact on 256/256 ASCII and 256/256 Bengali number
fields, then 160/256 mixtures derived from ASCII and 170/256 on the
corresponding mixtures derived from Bengali. In 69 pairs the first
digit was among the positions that switched script.
It preserved decimal value on 409/512 mixed fields, counting a
non-digit as an error. Every new fit was exact in all four views.
That ceiling limits sensitivity to small losses. Next use fresh
alphanumeric contexts and wider type variation. Do not reuse the
Reader field study or the reserved numeral benchmark for selection.

## Verification and reproducibility

Use the [training recipe](../finetune/printed_words/train_retention.py)
at `e440ae5`, [paired reader](../finetune/printed_words/read_retention.py)
at `d2b1ca6` and [aggregate verifier](../eval/retention_study.py) at
`d008c4b`. One L40S ran training and inference in network-disabled
containers with PyTorch 2.8.0+cu128. Bind each verified checkpoint and
blind input read-only. The worker uses batch 32 with the original
FP32 recognition path. Keep the parent and both previous controls for
rollback. A separate implementation reproduced all 26 new run
receipts, 119 paired line measures and 154 paired field measures.
No service or weights were released.

| Record | SHA-256 |
| --- | --- |
| Model lock | `93b559f7ff25801687b21533761f3b875ed646ff9575c14d9141f74864a07731` |
| Blind lines | `b0acc543d2e4aeabcae85178b4ad13e64fcd1a1d8b165757b7e23fd6bf23a1a6` |
| Blind isolated fields | `4aa03e13ecc89ca41d3e4a37c6cf3bb911f7c8f490851d352c20e1a1544b80ad` |
| Aggregate output | `a8349e327bd74ac67ef73af3073a40f420f39a2936b29108e86b704b88b014b9` |
