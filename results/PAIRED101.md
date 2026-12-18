# Handwriting crop corrections lost conjuncts on the same detected lines

**Keep the detector's original rectangles.** The width check in
[study 98](GUARD98.md) found one more line and raised the number of
exact readings from 251 to 258. On the **697 linked lines with
unchanged detection assignments**, it also lost 31 correct Bengali
conjuncts and gained 17. None of those gains or losses depended on
how equal-cost edits were aligned. The total difference can range
from **−15 to −13** under independent tie choices. Neither the new
detection nor the scoring convention explains the loss.

This [secondary analysis](../finetune/hand_lines/PAIRED101.md) uses the
original 33 scanned pages and saved readings. They are from the
BN-HTRd v4 training archive by Md Ataur Rahman et al., CC BY 4.0.
See the [source and preparation](../finetune/hand_lines/DATA.md).
All eight folders were excluded from fitting but have already been
used for diagnostics. No new recognition, training or test images
entered this study.

## Separating detection from reading

Base keeps each detector rectangle. Learned applies the trained
edge corrections. Guard keeps a correction if it fits the original
or a smaller padded width class. Every original was supported here.
All methods retain the same 705 ordered proposals. The polygon match
is recomputed separately from each set of boxes and uses no text.
A shared match requires identical scan, annotation and detector
proposal. The assigned rectangle itself can change.

All three methods matched the same four unlabelled annotations.
Base had four extra proposals. Learned and Guard each had three.
For these line metrics a missed reference receives an empty answer.
The page results in [study 98](GUARD98.md) also charge text from
extra proposals and use only fully labelled pages.

| Guard versus Base with the character prior | Linked lines | Graphemes | Edits, Base → Guard | Exact lines | Correct conjuncts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same assigned proposal | 697 | 19,926 | 1,539 → 1,546 | 251 → 257 | 1,282 → 1,268 |
| Newly matched | 1 | 4 | 4 → 0 | 0 → 1 | 0 → 0 |
| Missed by both | 4 | 23 | 23 → 23 | 0 → 0 | 0 → 0 |
| All linked lines | 702 | 19,953 | 1,566 → 1,569 | 251 → 258 | 1,282 → 1,268 |

There were no lost or reassigned matches. Learned gained the same
match as Guard. On the 697 shared lines, Guard gained 35 exact
readings and lost 29. One more line became correct when first
matched. All 91 references containing digits were in the shared
group. Script-preserving exact sequences improved from 57 to 59.
Correct decimal sequences improved from 75 to 77. Both gains had
zero losses. One line without digits acquired a numeric reading
under each method.

## How much can edit ties change?

A conjunct counts only when its complete grapheme, including
attached vowel marks, matches the reference. Repeating a grapheme
can make it possible to match either occurrence in equally short
edit paths. We recorded the original diagonal-first score, the
minimum and maximum number of correct conjuncts among all shortest
paths, and the reference positions correct on every path or on
any path. We computed the total bounds directly because two
individually possible matches might be mutually exclusive.

| Same 697 detections, prior | References | Base | Guard | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reph | 199 | 165 | 165 | 2 | 2 |
| Three or more consonants | 37 | 26 | 28 | 2 | 0 |
| Ya-phala | 299 | 258 | 256 | 5 | 7 |
| Ra-phala | 279 | 254 | 249 | 1 | 6 |
| Other two-consonant forms | 677 | 579 | 570 | 7 | 16 |
| Total | 1,491 | 1,282 | 1,268 | 17 | 31 |

One ra-phala position had ambiguous credit under both readings.
The total ranges are 1,282–1,283 for Base and 1,268–1,269 for Guard.
The bound permits each route to break ties independently even on
an identical string. These ranges describe edit alignments on the
observed data. They give no sampling uncertainty.

| Same matches in each comparison | Lines | Change in edits | Change in exact lines | Conjunct gains / losses | Possible net conjunct change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard − Base, prior | 697 | +7 | +6 | 17 / 31 | −15 to −13 |
| Learned − Base, prior | 697 | 0 | +6 | 18 / 33 | −16 to −14 |
| Guard − Learned, prior | 698 | +7 | 0 | 2 / 1 | 0 to +2 |
| Guard − Base, plain | 697 | −8 | +4 | 23 / 25 | −4 to 0 |
| Learned − Base, plain | 697 | −17 | +6 | 24 / 28 | −6 to −2 |
| Guard − Learned, plain | 698 | +9 | −2 | 3 / 1 | 0 to +4 |

Without the character prior the Guard comparison reaches zero under
some tie choices. That search also leaves more grapheme errors
overall, with 1,740 for Base and 1,732 for Guard on the same 697
detections. It goes from three to four invented-digit lines.

## Where the recognition differences appear

Each section of the table divides the same 697 matches into
disjoint groups. The changes are Guard minus Base with the prior.
Natural width is the resized line width before adding margins and
padding. Height is the height of the source rectangle.

| Group | Lines | Change in edits | Change in exact lines | Conjunct gains / losses |
| --- | ---: | ---: | ---: | ---: |
| Less familiar wording | 562 | +33 | −3 | 14 / 29 |
| Remaining wording | 135 | −26 | +9 | 3 / 2 |
| Lower padded width | 8 | −3 | −1 | 0 / 0 |
| Same padded width | 689 | +10 | +7 | 17 / 31 |
| Higher padded width | 0 | — | — | — |
| Lower natural width | 288 | +9 | −9 | 6 / 11 |
| Same natural width | 42 | −1 | +1 | 1 / 0 |
| Higher natural width | 367 | −1 | +14 | 10 / 20 |
| Shorter source crop | 271 | +17 | +3 | 8 / 14 |
| Same height | 194 | +5 | 0 | 3 / 5 |
| Taller source crop | 232 | −15 | +3 | 6 / 12 |

All observed conjunct changes were inside the unchanged padded
width class. The class alone cannot protect recognition. Source
scale, the location of ink, surrounding strokes and decoder context
can all vary at once. To distinguish those effects, a new experiment
would have to control the resize transform independently of which
source pixels enter the crop. These breakdowns cannot select a rule
for a particular writer or length.

## Reproduction

Run [the CPU analysis](../eval/hand_paired101.py) from `12c4e74`
with the [study 98 image interpreter](../finetune/hand_lines/GUARD98-RUN.md)
and a fresh private score destination in the same lab layout.

```sh
umask 077
"$P" -B -m unittest eval.test_hand_paired101 eval.test_hand_guard98_score
"$P" -B -m eval.hand_paired101 "$L"
```

A separate implementation counted optimal paths with forward and
backward multiplicities, then bounded the conjunct totals using
weighted edits. It checked 187,881 short edit paths, 20,931 target
masks and 11,292 previous measurements. We compared 3,680 aggregate
cell values and 270 class values directly. All matched. The
independent proof reproduced byte for byte.

| Evidence | SHA-256 |
| --- | --- |
| Decoded observations | `7a1977088333bd86f34229db334259dbc5ad2e509497e2bb6fd769979a160d2e` |
| Original score | `acf7a3c77ca186a09140cd89690dd231dfdccebdfcd730678ec4571c67ac101d` |
| Paired score | `8cc578fd084024cd112836e4db819de7b84ee51445346cfc75bcecc087729197` |
| Independent proof | `264589e8f4b41561d9ab56061167c22da5da9300eb7eab9604b1e883b40b9c6d` |
