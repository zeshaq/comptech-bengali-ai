# Twelve high-scoring readings can agree on a wrong number

**Continue manual checks of numeric evidence.** Even the strictest
rule passed 27 bands containing 53 unflagged numeric errors. It also
withheld 1,668 bands, including 693 on which the original reading was
already correct. Only 1,985 of 3,072 numeric fields were correct without
review (64.62%). Only 3,452 of 5,120 positive bands passed (67.42%).
The [prespecified rule](../finetune/printed_words/REVIEW81.md) required
zero errors, at least 95% of fields correct automatically and at least
90% of positive bands passed. It failed all three requirements.

## What the rules could see

This is a secondary analysis of the [same synthetic observations](SPACING78.md).
The output is always Varied with reader seed 1217. A rule can only
refer a whole band for review. All passes everything. Single requires
nonempty words with each score at least 0.99. Readers requires that
condition and identical ordered boxes and NFC text from all three
Varied readers. Boundaries checks four boundary classifiers with a
single reader. Joint checks all twelve combinations. A blank can
pass as an empty list. All 128 plain and 128 ruled controls passed
correctly. No labels, roles or page information entered the decisions.

We sealed every decision before scoring. The 12 predictions share
training and code, so agreement does not represent 12 independent
opinions. No output was joined, repaired, retrained or rescored.

| Across 5,376 unique bands | All | Single | Readers | Boundaries | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Positive passed / 5,120 | 5,120 | 4,340 | 4,226 | 3,527 | 3,452 |
| Bands referred | 0 | 780 | 894 | 1,593 | 1,668 |
| Numeric fields referred | 0 | 604 | 705 | 985 | 1,053 |
| Automatically correct fields | 2,802 | 2,352 | 2,265 | 2,050 | 1,985 |
| Passed fields that failed | 270 | 116 | 102 | 37 | 34 |
| Extra numeric claims | 125 | 86 | 76 | 20 | 19 |
| Unflagged total | 395 | 202 | 178 | 57 | 53 |
| Unflagged per 100 reference fields | 12.86 | 6.58 | 5.79 | 1.86 | 1.73 |
| Bands with unflagged errors | 256 | 105 | 90 | 30 | 27 |
| Missed or wrong nonnumeric words | 1,559 | 1,115 | 1,054 | 286 | 262 |

Joint avoided 149 unflagged errors relative to Single while withholding
367 additional correct fields. Of the 34 remaining failed fields, 30
failed isolation or location. Nine had split ink, 23 had shared ink
and 17 lacked a box match. Those flags overlap. The four failures on
isolated fields changed digit values in Bengali codes. The 19 extras
include 15 unmatched numeric outputs and four numeric outputs attached
to non-numeric references. All 53 errors occurred on bands with actual
numbers. An unmatched claim counts once even when the source field also
fails. A matched wrong value counts once as a field error.

## Which fields the strictest rule passed

Count each reference word containing digits once. A correct field
needs an ordered, text-independent match at intersection over union
of at least 0.50, exclusive ink contact and exact NFC text. Referred
fields stay in the denominator. The first four rows partition the
3,072 fields. Subsequent sections overlap. Field script describes
the digits in one reference word. The final four rows use the pattern
of the entire code before any split into two values.

| Joint by field | Total | Correct | Referred | Boundary failure | Wrong value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 1,536 | 1,115 | 398 | 19 | 4 |
| Integer | 512 | 372 | 135 | 5 | 0 |
| Price | 512 | 347 | 162 | 3 | 0 |
| Stock ID | 512 | 151 | 358 | 3 | 0 |
| Initial zero | 1,004 | 643 | 346 | 13 | 2 |
| No initial zero | 2,068 | 1,342 | 707 | 17 | 2 |
| ASCII | 1,536 | 890 | 635 | 11 | 0 |
| Bengali | 1,024 | 709 | 297 | 14 | 4 |
| Mixed | 512 | 386 | 121 | 5 | 0 |
| Code pattern ASCII | 384 | 283 | 97 | 4 | 0 |
| Code pattern Bengali | 384 | 252 | 122 | 6 | 4 |
| Alternating | 384 | 284 | 96 | 4 | 0 |
| Two script blocks | 384 | 296 | 83 | 5 | 0 |

The unrestricted reading had 186 boundary failures, 36 wrong values
and 48 errors around otherwise correct digits. None of the four score
rules passed a field whose only mistake was surrounding text or script.
Extra claims belong to a band, so we report them separately.

| Joint by spacing | Bands passed / total | Numeric fields | Correct | Referred | Failed | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary compact | 768 / 1,024 | 384 | 258 | 125 | 1 | 2 |
| Ordinary middle | 723 / 1,024 | 384 | 235 | 148 | 1 | 2 |
| Ordinary narrow | 570 / 1,024 | 384 | 170 | 208 | 6 | 3 |
| Ordinary uneven | 645 / 1,024 | 384 | 207 | 174 | 3 | 3 |
| Compact one code | 182 / 256 | 256 | 177 | 74 | 5 | 3 |
| Compact two codes | 207 / 256 | 512 | 408 | 98 | 6 | 2 |
| Tracked one code | 172 / 256 | 256 | 170 | 84 | 2 | 0 |
| Tracked two codes | 185 / 256 | 512 | 360 | 142 | 10 | 4 |

## Page coverage and review cost

Each of the 4,096 supplied page maps contains six bands. The first row
below credits a correctly placed word on an automatic band even if
another band was referred. Every other row requires the entire page
to pass. A correct page also needs all spaces, all words and no
unflagged error. Joint delivered 449 complete correct pages (10.96%).
The outcomes of manual reviews are unknown.

| Measure | All | Single | Readers | Boundaries | Joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correct placed words / 86,016 | 78,700 | 67,292 | 65,548 | 57,912 | 56,668 |
| Pages passed / 4,096 | 4,096 | 1,828 | 1,557 | 675 | 586 |
| Pages passed and correct | 1,229 | 687 | 599 | 505 | 449 |
| Pages passed with errors | 2,867 | 1,141 | 958 | 170 | 137 |
| Pages with unflagged numeric errors | 968 | 225 | 171 | 26 | 23 |
| Correct words on passed pages | 78,700 | 35,591 | 30,327 | 13,737 | 11,901 |

Paired percentage-point changes below use 5,000 joint draws of 256
whole source groups with replacement in digest order, PCG64 seed
8101, and linear 2.5th and 97.5th percentiles. Each draw divides unflagged
errors by all reference fields in that draw, including referrals.
The review column uses all bands.

| Later minus earlier | Automatically correct fields | Unflagged errors | Bands referred | Correct automatic pages |
| --- | ---: | ---: | ---: | ---: |
| Joint − Single | −11.95 [−13.76, −10.20] | −4.85 [−6.41, −3.43] | +16.52 [15.16, 17.99] | −5.81 [−7.79, −4.03] |
| Readers − Single | −2.83 [−3.95, −1.82] | −0.78 [−1.47, −0.26] | +2.12 [1.49, 2.81] | −2.15 [−3.56, −0.93] |
| Boundaries − Single | −9.83 [−11.34, −8.39] | −4.72 [−6.22, −3.32] | +15.12 [13.82, 16.50] | −4.44 [−6.05, −3.00] |
| Joint − Readers | −9.11 [−10.58, −7.69] | −4.07 [−5.53, −2.78] | +14.40 [13.10, 15.76] | −3.66 [−5.10, −2.39] |
| Joint − Boundaries | −2.12 [−3.08, −1.26] | −0.13 [−0.30, 0.00] | +1.40 [0.91, 1.93] | −1.37 [−2.39, −0.49] |

## Reproduction

See the [run instructions](../finetune/printed_words/SPACING78-RUN.md)
and [scoring code](../eval/print_review81_study.py). The baseline
reproduced the Varied 1217 results. A separate CPU implementation
recomputed the decisions, geometry, numeric failures, referral costs
and all ten paired comparisons. All 19,225 shared values checked
after aligning stratum names. No document, service or caller changed.

| Private evidence | SHA-256 |
| --- | --- |
| Decision receipt | `082b8c6caca866b775b11fa90ccb313f533551437cccd48935ea168bc1005555` |
| Decisions in anonymous order | `d65c4c26cfc208443de5e917c702fb24c355e7c28c93faf1ff5be0eda66aaae5` |
| Aggregate | `1c2962dc069d87748891dbf8d9e28ffcaa46bd162ce36cccf46044d69bc68bab` |
| Independent checker | `471f236c1980b8b20bbeaf744af2c5c83aa8473a450c39aab224214faae2d615` |
| Independent aggregate | `33949dbd5426bcf011d35e6913d9d2032808210b5e2fc5bc93ebe16c91752e67` |
