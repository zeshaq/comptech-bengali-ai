# Transfer from printed fields to handwritten numerals · 17 December 2026

**Printed fields helped the base adapter read single digits.** Replacing
256 blank controls with printed examples improved exact Bengali readings
by 8.4 percentage points on normal singles, 4.0 on faint and 3.6 on small.
The corresponding changes for the v1 adapter were +1.2, +0.8 and −2.0
points. Neither parent showed consistent gains on four-digit strings.

**All four adapters scored 0/250 on small four-digit strings.** All
1,000 adapter answers contained internal whitespace. The fixed test
requires one uninterrupted sequence. A [separate diagnostic](#spacing-diagnostic)
found 180–208 correct sequences per adapter after removing whitespace.
Blindly joining digits in documents could merge distinct values.

The six models read the same 500 new BanglaLekha forms in three views,
giving 9,000 answers. We fixed the [source and selection](#source-and-selection),
[models](#six-fixed-arms) and [outcomes](#outcomes) before inference.
These synthetic layouts provide an offline transfer check. They do not
evaluate Document Reader, AI Gateway or a release. We kept all six arms
and used none of these results for training, tuning or checkpoint selection.

## Effect of replacing blanks with printed fields

Compare each **fields** adapter with the **full** adapter on the same
parent, training for the same number of updates. Each row pairs 250 forms.
**Exact** requires the full Bengali answer, ignoring outer whitespace.
**Mapped** additionally accepts ASCII equivalents and keeps all leading
zeroes. Within each cell, gains / losses precede the change in percentage
points and its descriptive 95% paired bootstrap interval. Mapped gains
resolve value errors and mapped losses introduce them. The last column
counts newly wrong / resolved digit-only mismatches. Moving from a wrong
number to malformed text can reduce that count while leaving a value error.

| Input | Parent | View | Exact | Mapped | Wrong digits |
| --- | --- | --- | ---: | ---: | ---: |
| Single | Base | normal | 21 / 0 · +8.4 [+4.8, +12.0] | 8 / 0 · +3.2 [+1.2, +5.6] | 0 / 2 |
| Single | Base | faint | 10 / 0 · +4.0 [+2.0, +6.8] | 8 / 0 · +3.2 [+1.2, +5.6] | 2 / 2 |
| Single | Base | small | 9 / 0 · +3.6 [+1.6, +6.0] | 8 / 0 · +3.2 [+1.2, +5.6] | 2 / 3 |
| Single | v1 | normal | 7 / 4 · +1.2 [−1.2, +4.0] | 2 / 1 · +0.4 [−0.8, +2.0] | 1 / 0 |
| Single | v1 | faint | 8 / 6 · +0.8 [−2.0, +4.0] | 1 / 6 · −2.0 [−4.0, 0.0] | 6 / 1 |
| Single | v1 | small | 1 / 6 · −2.0 [−4.4, 0.0] | 1 / 6 · −2.0 [−4.4, 0.0] | 6 / 0 |
| Four | Base | normal | 4 / 6 · −0.8 [−3.2, +1.6] | 4 / 6 · −0.8 [−3.2, +1.6] | 5 / 4 |
| Four | Base | faint | 3 / 1 · +0.8 [−0.8, +2.4] | 3 / 1 · +0.8 [−0.8, +2.4] | 2 / 3 |
| Four | Base | small | 0 / 0 · 0.0 [0.0, 0.0] | 0 / 0 · 0.0 [0.0, 0.0] | 0 / 0 |
| Four | v1 | normal | 6 / 3 · +1.2 [−1.2, +3.6] | 6 / 3 · +1.2 [−1.2, +3.6] | 3 / 1 |
| Four | v1 | faint | 3 / 4 · −0.4 [−2.4, +1.6] | 3 / 4 · −0.4 [−2.4, +1.6] | 2 / 1 |
| Four | v1 | small | 0 / 0 · 0.0 [0.0, 0.0] | 0 / 0 · 0.0 [0.0, 0.0] | 0 / 0 |

For base singles the fields adapter gained eight mapped matches and lost
none in each view. For v1 faint singles the extra two exact matches on
balance came with five fewer mapped matches. A zero difference between
the adapters on small composites reflects failure in both arms.

## Spacing diagnostic

This check followed inspection of the aggregate scores. The prespecified
scores above retain all interior spaces. A second pass through the saved
answers counted decimal characters and deleted whitespace for diagnosis
only. It retained punctuation and letters. We did not rerun inference.

All 250 small composites were 312 × 96 grayscale images. Each of their
1,000 centered 32 × 32 glyph boxes contained black ink and 23–518 pixels
darker than 128. All pixels outside those boxes were white. Image hashes
and order matched the locked manifest for every answer in every arm.

The first four columns after the model partition 250 trimmed answers.
**Right** and **Wrong** contain only Bengali or ASCII digits, scored after
ASCII mapping. **Spaced** contains digits and whitespace only. **Other**
contains at least one further character. The last pair counts full matches
after removing all whitespace, first in Bengali and then with ASCII mapped.

| Model | Right | Wrong | Spaced | Other | Bengali / mapped without whitespace |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 94 | 94 | 36 | 26 | 59 / 115 |
| Base full | 0 | 0 | 235 | 15 | 172 / 182 |
| Base fields | 0 | 0 | 239 | 11 | 173 / 180 |
| v1 | 160 | 74 | 9 | 7 | 3 / 165 |
| v1 full | 0 | 0 | 239 | 11 | 204 / 207 |
| v1 fields | 0 | 0 | 241 | 9 | 205 / 208 |

Counts below include every Bengali and ASCII digit in the trimmed answer,
regardless of surrounding text. The Bengali and ASCII columns count
characters. The remaining numeric columns count answers. The single
capped stock v1 answer contributed 256 ASCII digits.

| Model | Bengali | ASCII | Under 4 digits | Exactly 4 | Over 4 | Four with one space between each |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 456 | 564 | 9 | 211 | 30 | 19 |
| Base full | 968 | 19 | 14 | 234 | 2 | 231 |
| Base fields | 977 | 12 | 11 | 238 | 1 | 235 |
| v1 | 20 | 1,215 | 13 | 232 | 5 | 4 |
| v1 full | 986 | 3 | 9 | 241 | 0 | 226 |
| v1 fields | 987 | 3 | 9 | 241 | 0 | 228 |

Even within the digits-and-whitespace group, 53, 59, 32 and 33 answers
still had wrong digit sequences for base full, base fields, v1 full and
v1 fields respectively. The reduced glyph size also increases relative
separation. These results cannot isolate a spacing effect from a size effect.

## Full answer counts

Each row covers 250 forms. Untrimmed exact counts equal the **Exact**
column throughout. **Mapped** plus **Wrong digits**, **Other** and empty
answers sum to 250. **Other** counts malformed nonempty answers, including
internal spaces. Value errors equal 250 minus mapped successes. **Edits**
sums the codepoint edit distances against the Bengali references.

Of all 9,000 answers, one was empty (v1 full, small single) and one hit
the generation cap (stock v1, small composite, counted in wrong digits).
The empty answer replaced a correct normal reading and appeared only
with v1 full. Switching to v1 fields resolved that omission. The stock v1
cap appeared only after shrinking the glyphs. Neither v1 adapter hit the
cap, though both still failed the format check on this example.

| Input | Model | View | Exact | Mapped | Wrong digits | Other | Edits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Single | Base | normal | 2 | 200 | 21 | 29 | 254 |
| Single | Base | faint | 2 | 190 | 18 | 42 | 257 |
| Single | Base | small | 9 | 178 | 16 | 56 | 246 |
| Single | Base full | normal | 134 | 221 | 14 | 15 | 118 |
| Single | Base full | faint | 187 | 215 | 13 | 22 | 66 |
| Single | Base full | small | 219 | 220 | 18 | 12 | 32 |
| Single | Base fields | normal | 155 | 229 | 12 | 9 | 98 |
| Single | Base fields | faint | 197 | 223 | 13 | 14 | 54 |
| Single | Base fields | small | 228 | 228 | 17 | 5 | 24 |
| Single | v1 | normal | 0 | 198 | 16 | 36 | 254 |
| Single | v1 | faint | 0 | 192 | 23 | 35 | 259 |
| Single | v1 | small | 2 | 189 | 4 | 57 | 287 |
| Single | v1 full | normal | 184 | 227 | 10 | 13 | 68 |
| Single | v1 full | faint | 211 | 224 | 17 | 9 | 43 |
| Single | v1 full | small | 224 | 224 | 16 | 9 | 28 |
| Single | v1 fields | normal | 187 | 228 | 11 | 11 | 67 |
| Single | v1 fields | faint | 213 | 219 | 22 | 9 | 41 |
| Single | v1 fields | small | 219 | 219 | 22 | 9 | 32 |
| Four | Base | normal | 42 | 129 | 88 | 33 | 790 |
| Four | Base | faint | 65 | 127 | 74 | 49 | 678 |
| Four | Base | small | 46 | 94 | 94 | 62 | 765 |
| Four | Base full | normal | 181 | 182 | 51 | 17 | 85 |
| Four | Base full | faint | 166 | 166 | 52 | 32 | 106 |
| Four | Base full | small | 0 | 0 | 0 | 250 | 845 |
| Four | Base fields | normal | 179 | 180 | 52 | 18 | 89 |
| Four | Base fields | faint | 168 | 168 | 51 | 31 | 100 |
| Four | Base fields | small | 0 | 0 | 0 | 250 | 840 |
| Four | v1 | normal | 1 | 159 | 74 | 17 | 1018 |
| Four | v1 | faint | 1 | 160 | 69 | 21 | 1033 |
| Four | v1 | small | 3 | 160 | 74 | 16 | 1273 |
| Four | v1 full | normal | 181 | 181 | 30 | 39 | 89 |
| Four | v1 full | faint | 173 | 173 | 34 | 43 | 92 |
| Four | v1 full | small | 0 | 0 | 0 | 250 | 787 |
| Four | v1 fields | normal | 184 | 184 | 32 | 34 | 78 |
| Four | v1 fields | faint | 172 | 172 | 35 | 43 | 93 |
| Four | v1 fields | small | 0 | 0 | 0 | 250 | 782 |

### Leading zeroes

Exact / mapped matches among 25 four-digit strings starting with zero.
No reading in any cell deleted just the leading zero. Other errors still
matter, particularly when the entire string fails the format check.

| Model | Normal | Faint | Small |
| --- | ---: | ---: | ---: |
| Base | 2 / 8 | 4 / 8 | 8 / 9 |
| Base full | 18 / 18 | 16 / 16 | 0 / 0 |
| Base fields | 18 / 18 | 17 / 17 | 0 / 0 |
| v1 | 0 / 9 | 0 / 9 | 0 / 8 |
| v1 full | 18 / 18 | 18 / 18 | 0 / 0 |
| v1 fields | 18 / 18 | 18 / 18 | 0 / 0 |

## Paired detail

<details>
<summary>Faint and small views compared with the same normal forms</summary>

Gains / losses, percentage points and intervals follow the primary table.
Loss causes partition normal-exact answers lost in the new view, in order
of script only / wrong digits / malformed / empty. The final column covers
all new / resolved wrong digit-only strings across the 250 pairs.

| Input | Model | View | Exact | Mapped | Loss causes | Wrong digits |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Single | Base | faint | 0 / 0 · 0.0 [0.0, 0.0] | 5 / 15 · −4.0 [−7.6, −0.4] | 0 / 0 / 0 / 0 | 4 / 7 |
| Single | Base | small | 8 / 1 · +2.8 [+0.4, +5.2] | 6 / 28 · −8.8 [−13.2, −4.8] | 0 / 0 / 1 / 0 | 4 / 9 |
| Single | Base full | faint | 56 / 3 · +21.2 [+16.0, +26.4] | 5 / 11 · −2.4 [−5.6, +0.4] | 0 / 1 / 2 / 0 | 3 / 4 |
| Single | Base full | small | 91 / 6 · +34.0 [+27.2, +40.4] | 14 / 15 · −0.4 [−4.8, +3.6] | 0 / 4 / 2 / 0 | 11 / 7 |
| Single | Base fields | faint | 45 / 3 · +16.8 [+12.0, +22.0] | 4 / 10 · −2.4 [−5.2, +0.4] | 0 / 2 / 1 / 0 | 6 / 5 |
| Single | Base fields | small | 79 / 6 · +29.2 [+22.8, +35.6] | 11 / 12 · −0.4 [−4.0, +3.6] | 0 / 6 / 0 / 0 | 13 / 8 |
| Single | v1 | faint | 0 / 0 · 0.0 [0.0, 0.0] | 5 / 11 · −2.4 [−5.6, +0.4] | 0 / 0 / 0 / 0 | 9 / 2 |
| Single | v1 | small | 2 / 0 · +0.8 [0.0, +2.0] | 11 / 20 · −3.6 [−8.0, +0.8] | 0 / 0 / 0 / 0 | 2 / 14 |
| Single | v1 full | faint | 35 / 8 · +10.8 [+5.6, +16.0] | 5 / 8 · −1.2 [−4.0, +1.6] | 0 / 8 / 0 / 0 | 9 / 2 |
| Single | v1 full | small | 46 / 6 · +16.0 [+10.8, +21.6] | 5 / 8 · −1.2 [−4.0, +1.6] | 0 / 5 / 0 / 1 | 8 / 2 |
| Single | v1 fields | faint | 38 / 12 · +10.4 [+4.8, +16.0] | 4 / 13 · −3.6 [−6.8, −0.4] | 0 / 12 / 0 / 0 | 14 / 3 |
| Single | v1 fields | small | 41 / 9 · +12.8 [+7.6, +18.4] | 3 / 12 · −3.6 [−6.8, −0.8] | 0 / 9 / 0 / 0 | 13 / 2 |
| Four | Base | faint | 27 / 4 · +9.2 [+5.2, +13.6] | 15 / 17 · −0.8 [−5.2, +3.6] | 0 / 2 / 2 / 0 | 11 / 25 |
| Four | Base | small | 32 / 28 · +1.6 [−4.4, +7.2] | 29 / 64 · −14.0 [−21.6, −6.8] | 5 / 4 / 19 / 0 | 46 / 40 |
| Four | Base full | faint | 9 / 24 · −6.0 [−10.4, −1.6] | 9 / 25 · −6.4 [−10.8, −2.0] | 0 / 15 / 9 / 0 | 15 / 14 |
| Four | Base full | small | 0 / 181 · −72.4 [−78.0, −66.8] | 0 / 182 · −72.8 [−78.4, −67.2] | 0 / 0 / 181 / 0 | 0 / 51 |
| Four | Base fields | faint | 10 / 21 · −4.4 [−8.8, 0.0] | 10 / 22 · −4.8 [−9.2, −0.4] | 0 / 14 / 7 / 0 | 14 / 15 |
| Four | Base fields | small | 0 / 179 · −71.6 [−77.6, −66.0] | 0 / 180 · −72.0 [−78.0, −66.4] | 0 / 0 / 179 / 0 | 0 / 52 |
| Four | v1 | faint | 1 / 1 · 0.0 [−1.2, +1.2] | 11 / 10 · +0.4 [−3.2, +4.0] | 0 / 1 / 0 / 0 | 9 / 14 |
| Four | v1 | small | 3 / 1 · +0.8 [−0.8, +2.4] | 23 / 22 · +0.4 [−4.8, +6.0] | 0 / 1 / 0 / 0 | 25 / 25 |
| Four | v1 full | faint | 6 / 14 · −3.2 [−6.8, +0.4] | 6 / 14 · −3.2 [−6.8, +0.4] | 0 / 7 / 7 / 0 | 9 / 5 |
| Four | v1 full | small | 0 / 181 · −72.4 [−78.0, −66.8] | 0 / 181 · −72.4 [−78.0, −66.8] | 0 / 0 / 181 / 0 | 0 / 30 |
| Four | v1 fields | faint | 2 / 14 · −4.8 [−8.0, −1.6] | 2 / 14 · −4.8 [−8.0, −1.6] | 0 / 7 / 7 / 0 | 8 / 5 |
| Four | v1 fields | small | 0 / 184 · −73.6 [−79.2, −68.4] | 0 / 184 · −73.6 [−79.2, −68.4] | 0 / 0 / 184 / 0 | 0 / 32 |

</details>

<details>
<summary>Each adapter compared with its unadapted parent</summary>

The candidate is the named adapter. The baseline is stock base or stock v1
on those same 250 forms and the same view. Notation follows the primary table.

| Input | Variant | View | Exact | Mapped | Wrong digits |
| --- | --- | --- | ---: | ---: | ---: |
| Single | Base full | normal | 132 / 0 · +52.8 [+46.8, +59.2] | 26 / 5 · +8.4 [+4.0, +12.8] | 9 / 16 |
| Single | Base full | faint | 185 / 0 · +74.0 [+68.4, +79.2] | 36 / 11 · +10.0 [+4.8, +15.2] | 10 / 15 |
| Single | Base full | small | 210 / 0 · +84.0 [+79.2, +88.4] | 51 / 9 · +16.8 [+11.2, +22.4] | 14 / 12 |
| Single | Base fields | normal | 153 / 0 · +61.2 [+55.2, +67.2] | 33 / 4 · +11.6 [+7.2, +16.0] | 7 / 16 |
| Single | Base fields | faint | 195 / 0 · +78.0 [+72.8, +83.2] | 42 / 9 · +13.2 [+8.0, +18.4] | 11 / 16 |
| Single | Base fields | small | 219 / 0 · +87.6 [+83.2, +91.6] | 55 / 5 · +20.0 [+14.8, +26.0] | 12 / 11 |
| Single | v1 full | normal | 184 / 0 · +73.6 [+67.6, +78.8] | 32 / 3 · +11.6 [+7.2, +16.0] | 6 / 12 |
| Single | v1 full | faint | 211 / 0 · +84.4 [+79.6, +88.8] | 36 / 4 · +12.8 [+8.0, +17.6] | 10 / 16 |
| Single | v1 full | small | 222 / 0 · +88.8 [+84.8, +92.4] | 39 / 4 · +14.0 [+9.2, +19.2] | 13 / 1 |
| Single | v1 fields | normal | 187 / 0 · +74.8 [+68.8, +80.4] | 33 / 3 · +12.0 [+7.6, +16.8] | 7 / 12 |
| Single | v1 fields | faint | 213 / 0 · +85.2 [+80.8, +89.6] | 34 / 7 · +10.8 [+6.0, +16.0] | 15 / 16 |
| Single | v1 fields | small | 217 / 0 · +86.8 [+82.8, +90.8] | 38 / 8 · +12.0 [+6.8, +17.2] | 18 / 0 |
| Four | Base full | normal | 142 / 3 · +55.6 [+49.6, +62.4] | 68 / 15 · +21.2 [+14.8, +28.0] | 20 / 57 |
| Four | Base full | faint | 108 / 7 · +40.4 [+34.0, +46.8] | 60 / 21 · +15.6 [+9.2, +22.4] | 26 / 48 |
| Four | Base full | small | 0 / 46 · −18.4 [−23.2, −13.6] | 0 / 94 · −37.6 [−43.6, −31.6] | 0 / 94 |
| Four | Base fields | normal | 140 / 3 · +54.8 [+48.4, +61.6] | 66 / 15 · +20.4 [+14.0, +27.2] | 20 / 56 |
| Four | Base fields | faint | 109 / 6 · +41.2 [+34.8, +47.6] | 62 / 21 · +16.4 [+10.0, +23.2] | 25 / 48 |
| Four | Base fields | small | 0 / 46 · −18.4 [−23.2, −13.6] | 0 / 94 · −37.6 [−43.6, −31.6] | 0 / 94 |
| Four | v1 full | normal | 180 / 0 · +72.0 [+66.4, +77.6] | 50 / 28 · +8.8 [+2.0, +15.6] | 10 / 54 |
| Four | v1 full | faint | 172 / 0 · +68.8 [+63.2, +74.4] | 44 / 31 · +5.2 [−1.2, +12.0] | 12 / 47 |
| Four | v1 full | small | 0 / 3 · −1.2 [−2.8, 0.0] | 0 / 160 · −64.0 [−70.0, −57.6] | 0 / 74 |
| Four | v1 fields | normal | 183 / 0 · +73.2 [+67.6, +78.8] | 50 / 25 · +10.0 [+3.2, +16.8] | 12 / 54 |
| Four | v1 fields | faint | 171 / 0 · +68.4 [+62.8, +74.0] | 46 / 34 · +4.8 [−2.0, +11.6] | 13 / 47 |
| Four | v1 fields | small | 0 / 3 · −1.2 [−2.8, 0.0] | 0 / 160 · −64.0 [−70.0, −57.6] | 0 / 74 |

</details>

## Runtime and evidence

Each run used one reserved L40S, a fresh network-disabled container and
188 measured batches after one warm-up batch. The 134.91 seconds across
all arms include image reads, processing, generation and decoding.
Startup, loading, warm-up and output writes are excluded. Memory is peak
PyTorch allocator usage during measurement. Latency is the nearest-rank
95th percentile across batches, including the final batch of four.
The single pass in fixed order on a shared host limits speed comparisons.

| Model | Seconds | Images/s | Batch p95 ms | Allocated MiB | Reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 20.85 | 71.93 | 141 | 1944 | 2092 |
| v1 | 24.84 | 60.38 | 150 | 1954 | 2188 |
| Base full | 21.12 | 71.02 | 142 | 1943 | 2090 |
| Base fields | 21.04 | 71.28 | 145 | 1943 | 2090 |
| v1 full | 23.34 | 64.28 | 152 | 1954 | 2144 |
| v1 fields | 23.71 | 63.26 | 158 | 1954 | 2144 |

The protocol at `27982b5` fixed the input and scoring. Commit `6d74f3b`
bound the text-attention LoRAs to the archived trainers at `71cd1bb`
(full) and `5237448` (fields). Commit `f69afb3` froze the four reviewed
[checkpoint hashes](../eval/banglalekha_transfer_pins.json) before the
first prediction. The launcher checked all four reports and checkpoint
hashes ahead of the first arm. The inference files `scripts/bench_ocr.py`,
`finetune/ocr_adapter/adapter.py` and `finetune/ocr_adapter/predict.py`
came from `5237448`. The later visual-attention extensions were excluded.

All 18 returned files matched the source checksums. A separate local
calculation reconstructed the references, batch order and timing. It
matched the 36 outcome cells, 60 paired comparisons and 120 intervals.
The private aggregate JSON has SHA-256
`44fe12db8d5836e9c4503a95498182e2f3b7c045888cb17b301c204d5ed033fb`.
The [BN crop audit](BN-CROP-AUDIT.md) describes issues inherited by v1.
Unknown upstream overlap and the use of distinct synthetic strings limit
generalization. The 500 forms differ from the earlier 800, so differences
between those two studies cannot measure a model effect.

## Source and selection

The source is Nabeel Mohammed, Sifat Momen, Anowarul Abedin, Mithun Biswas,
Rafiqul Islam, Gautam Shom and Md. Shopon's [BanglaLekha-Isolated v2](https://doi.org/10.17632/hf6sf8zrkc.2),
published on [Mendeley Data](https://data.mendeley.com/datasets/hf6sf8zrkc/2/files/ffe73a3a-5999-4ad2-970f-3e14c141cdb1)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Biswas et al., Table 1 and Figure 2](https://arxiv.org/pdf/1703.10661#page=3)
map folders 51 through 60 to ০১২৩৪৫৬৭৮৯. Read only these ten classes.
Use form prefixes in memory to group files, without exporting them or
consulting spreadsheets. A form is a proxy for a writer. Writer identity
across datasets and pretraining overlap are unknown.

Reuse the [original inventory](../eval/banglalekha.py) of 19,748 numeral
images. Its ordered content hashes and duplicate-pixel exclusion yield
1,875 complete eligible forms. Skip the first 800 allocated to the
[earlier study](BANGLALEKHA-NUMERALS.md). Take ranks 801–1,050 for singles
and 1,051–1,300 for four-digit composites. Leave the final 575 unused.
The inventory digest, ordered selection, anonymous manifest and pairing
are checked independently by the [probe](../eval/banglalekha_transfer.py).

| SHA-256 commitment | Digest |
| --- | --- |
| Sorted form fingerprints | `673727ced303058326b15a665fc6628556f1e1884830cfa35500a56b737dff12` |
| Selected 500 × 10 ordered source file hashes | `8dcc1b4299bc8f6268f524a8f69f6f01b1047891ac5740774152b3164e530692` |
| Anonymous manifest bytes | `779ea80dcdf9b585ecd8887ce7c54d6b4214a5f3eecd7b1b4fd8d173cb347036` |
| Ordered tuples of form index, view, reference and PNG hash | `74e62d9bc78458f3725c0e1ff9f3d5c054c599bc28c33b9362256bf0c9794704` |

Seed 20261217 generates 25 shuffled permutations for singles and 25
triples of distinct nonzero offsets modulo ten for composites. Exclude
the earlier generator's offsets. Each triple uses every starting digit
in shuffled order. All 250 composites are distinct, use four different
glyphs from one form and differ from the earlier generated strings. Each
digit occurs 25 times per position, including 25 leading zeroes among
the composites. The 500 forms supply 1,250 distinct source glyphs. Repeated
digits, touching strokes and actual document context are outside this test.

## Matched views

Each form supplies one reference and three grayscale PNGs on white
96 × 96 or 312 × 96 canvases. Centers start at (48, 48) and advance
72 pixels horizontally. Do not recrop or rescale the final canvas.

* **Normal** uses the earlier rendering. Invert each glyph and fit it
  proportionally into a 64 × 64 box with Lanczos resampling.
* **Faint** maps every normal intensity `v` to
  `255 - ((255 - v) * 48 + 127) // 255`. This keeps white at 255 and
  uses the same maximum ink opacity as the [printed probe](../eval/field_contrast.py).
* **Small** fits each inverted source directly into a 32 × 32 box at the
  original center and full contrast.

Only anonymous hash-named PNGs and an ordered manifest of image hashes,
filenames and matching opaque IDs go to inference. Rebuild references on
the scoring machine. Each of the first 496 forms shares a batch with the
same seven other forms and keeps its position in all three views.
Shuffle whole batches with seed 20261218. For the last four forms rotate
the views across one full and one partial batch, with every view in that
last batch. These four forms have different batch contexts. Use this
identical order of 188 batches for every arm.

## Six fixed arms

Use stock printed base at `1429249a4aff1455812af052e58701cf2462684c`
and stock handwriting v1 at `89dff80b34cb7c70e914d75deb67d3ab414a3c02`
from the [pinned runner](../scripts/bench_ocr.py). For each parent, also
use both final [full-data LoRAs](../finetune/ocr_adapter/README.md).

| Suffix | BN lines | BPS lines | Empty controls | Printed fields | Updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| `-full` | 11,936 | 3,044 | 512 | 0 | 3,874 |
| `-fields` | 11,936 | 3,044 | 256 | 256 | 3,874 |

Both recipes use 15,492 examples, two epochs, seed 1217, rank 16, batch
eight and the same learning-rate schedule. The intervention adds printed
positives and removes half the blanks. It also changes token weights.
This design cannot identify the separate effects of these changes.

Run the six arms in order `base`, `v1`, `base-full`, `base-fields`,
`v1-full`, `v1-fields`. Use fresh network-disabled containers on the same
reserved L40S. Use PyTorch 2.8.0+cu128, Transformers 5.14.1, BF16, SDPA,
the ordinary dynamic cache, seed 42, greedy `OCR:`, at most 256 generated
tokens and batch eight. Preserve untrimmed answers privately. Record warm
image throughput, batch p95 and peak allocated and reserved allocator
memory. A single pass per arm describes runtime under shared host load.

## Outcomes

Report the 250 forms per length and view separately. The primary measure
is the count whose entire answer matches the Bengali reference after
outer whitespace removal. Include untrimmed exact counts and total
codepoint edits. No punctuation or internal whitespace is removed.

Map only ASCII digits to Bengali for the secondary value check. Preserve
order and leading zeroes. A value error is any failure to return that
digit sequence. Separate wrong digit-only strings, malformed nonempty
answers and empty answers. Count exact deletion of the initial zero when
the mapped output equals the last three digits of a leading-zero
composite. Show that count and both exact and mapped matches out of 25.
Report cap hits independently because they can overlap other outcomes.

For each arm compare faint and small to normal within form. Count every
loss of a normal-exact reading, including script-only changes, wrong
digits, malformed answers and omissions. Show gains too. For each parent,
compare fields with full within view and length. Report both variants
against stock as secondary comparisons. For exact and mapped success
report paired gains, losses, candidate minus control percentage points and
descriptive 95% percentile intervals from 2,000 paired form resamples
(seed 1217). Also count new and resolved errors. The 1,500 views represent
500 forms. Treat intervals as descriptive across the multiple comparisons.
They have no multiplicity adjustment.

## Reproduction and lock

Use Python 3.12.3 and Pillow 10.2.0. Set `IMAGES` to the source Images
directory. Keep `PRIVATE` and a new `INPUT` directory outside version
control. Two independent renders matched byte for byte. Separate checks
verified the selected source glyphs, geometry and pixel values of every
view.

```sh
umask 077
python3 -B -m unittest discover -s eval -p 'test_banglalekha*.py'
python3 -B eval/banglalekha_transfer.py prepare "$IMAGES" "$INPUT"
python3 -B eval/banglalekha_transfer.py check-input "$INPUT"
```

Collect the four private `training.json` reports and separate `sha256sum`
digests of each final `adapter.safetensors` from the training host. Keep
the checkpoints on that host. Verify the parent, data manifests, schedule,
completed epochs, blank targets and agreement of each pair of hashes.
These checks detect mistakes within a trusted workflow.

```sh
check_transfer_adapters() {
  python3 -B eval/banglalekha_transfer.py check-adapters "$@" \
    --base-full "$BASE_FULL_REPORT" "$BASE_FULL_SHA" \
    --base-fields "$BASE_FIELDS_REPORT" "$BASE_FIELDS_SHA" \
    --v1-full "$V1_FULL_REPORT" "$V1_FULL_SHA" \
    --v1-fields "$V1_FIELDS_REPORT" "$V1_FIELDS_SHA"
}
check_transfer_adapters > "$PRIVATE/proposed.json"
```

Compare the four distinct digests with the frozen
`eval/banglalekha_transfer_pins.json` before predicting anything.
Run `check_transfer_adapters --require-lock` and require success.
Follow the [reserved-device procedure](../docs/OCR-BENCH.md) with the
[adapter commands](../finetune/ocr_adapter/README.md). Use the exact
parent via `--model` and a fresh output per arm. Leave all training and
other evaluation data unmounted. Return only the private run directories
to the scoring machine. The scorer requires all six arms in one call.

```sh
python3 -B eval/banglalekha_transfer.py compare "$INPUT" \
  --base "$BASE" --v1 "$V1" \
  --base-full "$BASE_FULL" --base-fields "$BASE_FIELDS" \
  --v1-full "$V1_FULL" --v1-fields "$V1_FIELDS" > "$PRIVATE/aggregate.json"
```
