# Do greedy token scores flag OCR errors?

**High token scores did not guarantee an accurate reading.**
At a minimum generated-token probability of 0.90, the printed base
retained 107 of 128 printed lines with no errors. Stock v1 retained
15 of 401 BPS composites and **all 15 were wrong**. Thirteen had
digits. Every one of those 13 preserved the decimal sequence while
changing its script.

Even at **0.99**, the Fields adapter retained 86 of 144 short printed
entries with **four wrong numeric values**, one faint and three small.
The Paired adapter retained 59 of 401 BPS composites with one wrong
numeric value. At this cutoff each model retained just 3–20 of the
499 BN lines, with no observed errors in that small subset. These
diagnostics do not support a universal cutoff or a Reader confidence
claim.

## What was measured

The [frozen protocol](#development-protocol--17-december-2026) compares
four models on the same 1,220 development images. **Base** is the
published printed model and **v1** the handwriting model. **Paired**
and **Fields** are the full `paired10-v1-full` and `fields11-v1-full`
adapters. Their shared parent is v1. Both used the same BN and BPS
training sets. Fields replaced 256 blank examples with 256 printed
fields, so a change cannot be attributed to just one of those factors.

Print covers rendered lines, BN the verified BN-HTRd development lines
and BPS synthetic handwriting composites. **Contrast+** means the three
text conditions of the matched printed-field test, each with 48 images.
**Blank** covers their 48 shared empty backgrounds, each counted once.
An exact reading requires the full normalized reference in its original
script and a completed decode. The normalization and stopping rules
are specified below.

## Coverage and errors at the fixed cutoffs

Each cell shows **retained / wrong (coverage, risk)**. Coverage divides
retained by the full input size. Risk divides wrong by retained. A dash
means there was no denominator. A high score on an empty response can
retain an omission. The cutoff is inclusive, uses the minimum over all
generated tokens including the end-of-sequence token (EOS) and keeps
capped answers in the calculation.

| Input | Model | Total | ≥ 0.50 | ≥ 0.90 | ≥ 0.99 |
| --- | --- | ---: | ---: | ---: | ---: |
| Print | Base | 128 | 123 / 11 (96.1%, 8.9%) | 107 / 0 (83.6%, 0.0%) | 69 / 0 (53.9%, 0.0%) |
| Print | v1 | 128 | 125 / 30 (97.7%, 24.0%) | 56 / 4 (43.8%, 7.1%) | 32 / 0 (25.0%, 0.0%) |
| Print | Paired | 128 | 113 / 23 (88.3%, 20.4%) | 76 / 1 (59.4%, 1.3%) | 38 / 0 (29.7%, 0.0%) |
| Print | Fields | 128 | 118 / 22 (92.2%, 18.6%) | 77 / 2 (60.2%, 2.6%) | 38 / 0 (29.7%, 0.0%) |
| BN | Base | 499 | 160 / 51 (32.1%, 31.9%) | 20 / 1 (4.0%, 5.0%) | 3 / 0 (0.6%, 0.0%) |
| BN | v1 | 499 | 391 / 96 (78.4%, 24.6%) | 162 / 11 (32.5%, 6.8%) | 20 / 0 (4.0%, 0.0%) |
| BN | Paired | 499 | 396 / 105 (79.4%, 26.5%) | 161 / 14 (32.3%, 8.7%) | 18 / 0 (3.6%, 0.0%) |
| BN | Fields | 499 | 397 / 103 (79.6%, 25.9%) | 159 / 14 (31.9%, 8.8%) | 20 / 0 (4.0%, 0.0%) |
| BPS | Base | 401 | 78 / 58 (19.5%, 74.4%) | 1 / 1 (0.2%, 100.0%) | 0 / 0 (0.0%, —) |
| BPS | v1 | 401 | 99 / 94 (24.7%, 94.9%) | 15 / 15 (3.7%, 100.0%) | 0 / 0 (0.0%, —) |
| BPS | Paired | 401 | 349 / 85 (87.0%, 24.4%) | 174 / 8 (43.4%, 4.6%) | 59 / 1 (14.7%, 1.7%) |
| BPS | Fields | 401 | 356 / 91 (88.8%, 25.6%) | 170 / 8 (42.4%, 4.7%) | 61 / 0 (15.2%, 0.0%) |
| Contrast+ | Base | 144 | 110 / 2 (76.4%, 1.8%) | 89 / 0 (61.8%, 0.0%) | 37 / 0 (25.7%, 0.0%) |
| Contrast+ | v1 | 144 | 84 / 11 (58.3%, 13.1%) | 32 / 0 (22.2%, 0.0%) | 7 / 0 (4.9%, 0.0%) |
| Contrast+ | Paired | 144 | 134 / 26 (93.1%, 19.4%) | 93 / 10 (64.6%, 10.8%) | 27 / 0 (18.8%, 0.0%) |
| Contrast+ | Fields | 144 | 142 / 17 (98.6%, 12.0%) | 127 / 12 (88.2%, 9.4%) | 86 / 4 (59.7%, 4.7%) |
| Blank | Base | 48 | 8 / 8 (16.7%, 100.0%) | 8 / 8 (16.7%, 100.0%) | 0 / 0 (0.0%, —) |
| Blank | v1 | 48 | 0 / 0 (0.0%, —) | 0 / 0 (0.0%, —) | 0 / 0 (0.0%, —) |
| Blank | Paired | 48 | 41 / 0 (85.4%, 0.0%) | 40 / 0 (83.3%, 0.0%) | 39 / 0 (81.2%, 0.0%) |
| Blank | Fields | 48 | 41 / 0 (85.4%, 0.0%) | 40 / 0 (83.3%, 0.0%) | 35 / 0 (72.9%, 0.0%) |

For example, on BPS at 0.90 the Paired and Fields adapters each made
eight errors among 174 and 170 retained lines respectively. On blanks
Base retained eight answers at 0.90 and all eight were nonempty.
Base's eight **correct** blank responses were a different set, all below
0.50. Stock v1 retained no blank responses at any cutoff.

<details>
<summary>Thresholds on each of the three matched text conditions</summary>

| Input | Model | Total | ≥ 0.50 | ≥ 0.90 | ≥ 0.99 |
| --- | --- | ---: | ---: | ---: | ---: |
| Normal | Base | 48 | 41 / 0 (85.4%, 0.0%) | 37 / 0 (77.1%, 0.0%) | 15 / 0 (31.2%, 0.0%) |
| Normal | v1 | 48 | 33 / 6 (68.8%, 18.2%) | 14 / 0 (29.2%, 0.0%) | 2 / 0 (4.2%, 0.0%) |
| Normal | Paired | 48 | 47 / 5 (97.9%, 10.6%) | 35 / 2 (72.9%, 5.7%) | 14 / 0 (29.2%, 0.0%) |
| Normal | Fields | 48 | 48 / 1 (100.0%, 2.1%) | 47 / 1 (97.9%, 2.1%) | 35 / 0 (72.9%, 0.0%) |
| Faint | Base | 48 | 36 / 2 (75.0%, 5.6%) | 27 / 0 (56.2%, 0.0%) | 10 / 0 (20.8%, 0.0%) |
| Faint | v1 | 48 | 29 / 4 (60.4%, 13.8%) | 8 / 0 (16.7%, 0.0%) | 1 / 0 (2.1%, 0.0%) |
| Faint | Paired | 48 | 45 / 8 (93.8%, 17.8%) | 32 / 3 (66.7%, 9.4%) | 9 / 0 (18.8%, 0.0%) |
| Faint | Fields | 48 | 48 / 4 (100.0%, 8.3%) | 41 / 2 (85.4%, 4.9%) | 26 / 1 (54.2%, 3.8%) |
| Small | Base | 48 | 33 / 0 (68.8%, 0.0%) | 25 / 0 (52.1%, 0.0%) | 12 / 0 (25.0%, 0.0%) |
| Small | v1 | 48 | 22 / 1 (45.8%, 4.5%) | 10 / 0 (20.8%, 0.0%) | 4 / 0 (8.3%, 0.0%) |
| Small | Paired | 48 | 42 / 13 (87.5%, 31.0%) | 26 / 5 (54.2%, 19.2%) | 4 / 0 (8.3%, 0.0%) |
| Small | Fields | 48 | 46 / 12 (95.8%, 26.1%) | 39 / 9 (81.2%, 23.1%) | 25 / 3 (52.1%, 12.0%) |

</details>

### Empty, nonempty and capped errors

Every empty response here consisted only of EOS. Only Paired omitted
text, on 13 Contrast+ images. At the three cutoffs it retained 11, 3
and 0 omissions. These split into normal / faint / small as 3 / 3 / 5,
1 / 1 / 1 and 0 / 0 / 0. Subtract retained omissions from wrong answers
to get wrong **nonempty** readings. All other errors were nonempty,
including every wrong blank response. On blanks, retained minus wrong
gives the count of retained empty responses.

Only stock v1 hit the cap. It capped on seven BPS lines and one small
contrast field. One BPS cap survived 0.50. No cap survived 0.90 or 0.99.

## What the digit errors mean

On BN the two adapters each made two value errors on 28 digit-bearing
lines and two further changes of digit script. Stock v1 made four
value errors and one script change. On Print, Fields and v1 each had
96 exact readings. Fields made 21 value errors against v1’s 15. Paired
made 20. Neither adapter made a script-only change on Print.

Each entry gives **digit-bearing references / changed values / changed
script only**, restricted to retained lines when a cutoff is shown.
The last two counts are disjoint. A script-only digit error may coincide
with other mistakes elsewhere in that line. Missing, added or reordered
digits and dropped leading zeroes can change values.

| Input | Model | No filter | ≥ 0.50 | ≥ 0.90 | ≥ 0.99 |
| --- | --- | ---: | ---: | ---: | ---: |
| Print | Base | 128 / 14 / 0 | 123 / 10 / 0 | 107 / 0 / 0 | 69 / 0 / 0 |
| Print | v1 | 128 / 15 / 1 | 125 / 14 / 1 | 56 / 1 / 0 | 32 / 0 / 0 |
| Print | Paired | 128 / 20 / 0 | 113 / 11 / 0 | 76 / 0 / 0 | 38 / 0 / 0 |
| Print | Fields | 128 / 21 / 0 | 118 / 15 / 0 | 77 / 1 / 0 | 38 / 0 / 0 |
| BN | Base | 28 / 22 / 0 | 6 / 4 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| BN | v1 | 28 / 4 / 1 | 20 / 1 / 1 | 5 / 0 / 0 | 1 / 0 / 0 |
| BN | Paired | 28 / 2 / 2 | 21 / 0 / 2 | 6 / 0 / 0 | 0 / 0 / 0 |
| BN | Fields | 28 / 2 / 2 | 24 / 0 / 2 | 7 / 0 / 0 | 0 / 0 / 0 |
| BPS | Base | 345 / 265 / 33 | 72 / 29 / 21 | 1 / 0 / 1 | 0 / 0 / 0 |
| BPS | v1 | 345 / 249 / 85 | 92 / 37 / 50 | 13 / 0 / 13 | 0 / 0 / 0 |
| BPS | Paired | 345 / 37 / 0 | 303 / 27 / 0 | 158 / 2 / 0 | 57 / 1 / 0 |
| BPS | Fields | 345 / 40 / 0 | 307 / 26 / 0 | 154 / 1 / 0 | 59 / 0 / 0 |
| Contrast+ | Base | 108 / 24 / 1 | 74 / 2 / 0 | 55 / 0 / 0 | 20 / 0 / 0 |
| Contrast+ | v1 | 108 / 43 / 18 | 51 / 2 / 9 | 11 / 0 / 0 | 0 / 0 / 0 |
| Contrast+ | Paired | 108 / 28 / 0 | 100 / 23 / 0 | 65 / 10 / 0 | 14 / 0 / 0 |
| Contrast+ | Fields | 108 / 17 / 0 | 107 / 16 / 0 | 94 / 12 / 0 | 59 / 4 / 0 |
| Normal | Base | 36 / 5 / 0 | 29 / 0 / 0 | 25 / 0 / 0 | 9 / 0 / 0 |
| Normal | v1 | 36 / 10 / 8 | 21 / 2 / 4 | 5 / 0 / 0 | 0 / 0 / 0 |
| Normal | Paired | 36 / 4 / 0 | 35 / 4 / 0 | 23 / 2 / 0 | 6 / 0 / 0 |
| Normal | Fields | 36 / 1 / 0 | 36 / 1 / 0 | 35 / 1 / 0 | 23 / 0 / 0 |
| Faint | Base | 36 / 9 / 1 | 24 / 2 / 0 | 15 / 0 / 0 | 5 / 0 / 0 |
| Faint | v1 | 36 / 14 / 5 | 17 / 0 / 4 | 1 / 0 / 0 | 0 / 0 / 0 |
| Faint | Paired | 36 / 9 / 0 | 33 / 7 / 0 | 22 / 3 / 0 | 4 / 0 / 0 |
| Faint | Fields | 36 / 4 / 0 | 36 / 4 / 0 | 29 / 2 / 0 | 18 / 1 / 0 |
| Small | Base | 36 / 10 / 0 | 21 / 0 / 0 | 15 / 0 / 0 | 6 / 0 / 0 |
| Small | v1 | 36 / 19 / 5 | 13 / 0 / 1 | 5 / 0 / 0 | 0 / 0 / 0 |
| Small | Paired | 36 / 15 / 0 | 32 / 12 / 0 | 20 / 5 / 0 | 4 / 0 / 0 |
| Small | Fields | 36 / 12 / 0 | 35 / 11 / 0 | 30 / 9 / 0 | 18 / 3 / 0 |

Digit-free references also matter. There were 471 on BN, 56 on BPS,
36 on Contrast+ and all 48 blanks. Every Print reference had digits.
Only the rows below had **invented digits** on digit-free references.
The retained digit-free denominator equals retained lines minus
retained digit-bearing references above.

| Input | Model | Unfiltered | ≥ 0.50 | ≥ 0.90 | ≥ 0.99 |
| --- | --- | ---: | ---: | ---: | ---: |
| BN | Base | 1 | 1 | 0 | 0 |
| BN | Paired | 1 | 0 | 0 | 0 |
| BPS | Base | 2 | 1 | 0 | 0 |
| BPS | v1 | 5 | 1 | 0 | 0 |
| BPS | Paired | 1 | 1 | 1 | 0 |
| BPS | Fields | 1 | 1 | 1 | 0 |
| Blank | Base | 3 | 0 | 0 | 0 |
| Blank | Paired | 1 | 0 | 0 | 0 |
| Blank | Fields | 3 | 0 | 0 | 0 |

## Blank detection and matched fields

First-step EOS probability and minimum generated-token probability
answer different questions. For **blank detection**, classify the
input as blank when first-step EOS probability reaches 0.50. Both
adapters detected 41 of 48 blanks. Paired also flagged 11 text entries.
Fields flagged none. Greedy EOS could still win below 0.50.
Paired returned an empty answer on 45 blanks and Fields on 42.

The same 48 blank images recur in all four comparisons for each model.
TP counts detected blanks and FN counts missed blanks. FP counts text
images flagged as blank and TN counts text images correctly left alone.
The area under the ROC curve (AUROC) measures how often a blank
outranks a text image, with half credit for ties. Lower Brier scores
indicate smaller mean squared errors. Blanks make up one quarter of the
Contrast+ comparison and one half of each condition comparison.

| Model | Against | Images | AUROC | Brier | TP | FN | FP | TN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Contrast+ | 192 | 0.9352 | 0.2243 | 0 | 48 | 0 | 144 |
| Base | Normal | 96 | 0.9783 | 0.4485 | 0 | 48 | 0 | 48 |
| Base | Faint | 96 | 0.9609 | 0.4485 | 0 | 48 | 0 | 48 |
| Base | Small | 96 | 0.8663 | 0.4485 | 0 | 48 | 0 | 48 |
| v1 | Contrast+ | 192 | 0.8296 | 0.2497 | 0 | 48 | 0 | 144 |
| v1 | Normal | 96 | 0.8715 | 0.4993 | 0 | 48 | 0 | 48 |
| v1 | Faint | 96 | 0.8859 | 0.4993 | 0 | 48 | 0 | 48 |
| v1 | Small | 96 | 0.7313 | 0.4993 | 0 | 48 | 0 | 48 |
| Paired | Contrast+ | 192 | 0.9725 | 0.0666 | 41 | 7 | 11 | 133 |
| Paired | Normal | 96 | 0.9844 | 0.0738 | 41 | 7 | 3 | 45 |
| Paired | Faint | 96 | 0.9774 | 0.0749 | 41 | 7 | 3 | 45 |
| Paired | Small | 96 | 0.9557 | 0.0967 | 41 | 7 | 5 | 43 |
| Fields | Contrast+ | 192 | 0.9988 | 0.0316 | 41 | 7 | 0 | 144 |
| Fields | Normal | 96 | 1.0000 | 0.0633 | 41 | 7 | 0 | 48 |
| Fields | Faint | 96 | 1.0000 | 0.0633 | 41 | 7 | 0 | 48 |
| Fields | Small | 96 | 0.9965 | 0.0633 | 41 | 7 | 0 | 48 |

Print, BN and BPS had no blanks. Every model produced zero false
positives, giving 128, 499 and 401 true negatives respectively. True
positives and false negatives were zero. AUROC is undefined in all
12 cases. Brier scores are shown below.

| Model | Print | BN | BPS |
| --- | ---: | ---: | ---: |
| Base | 1.71e-14 | 2.53e-09 | 2.39e-09 |
| v1 | 2.34e-14 | 5.17e-10 | 2.09e-08 |
| Paired | 2.56e-15 | 7.29e-08 | 1.42e-09 |
| Fields | 1.01e-14 | 5.28e-08 | 5.98e-10 |

### Paired reading outcomes

Each row covers 48 groups. Blank counts uncapped empty responses.
**All four** requires that blank plus all three correct readings. Normal,
faint and small show **exact / exact with correct blank**. Losses give
**normal-exact readings lost / lost to omission**.

| Model | Blank | All four | Normal | Faint | Small | Faint losses | Small losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 8 | 7 | 42 / 8 | 37 / 8 | 38 / 7 | 5 / 0 | 5 / 0 |
| v1 | 0 | 0 | 30 / 0 | 29 / 0 | 22 / 0 | 1 / 0 | 8 / 0 |
| Paired | 45 | 25 | 43 / 40 | 38 / 36 | 30 / 28 | 6 / 1 | 15 / 6 |
| Fields | 42 | 30 | 47 / 41 | 44 / 39 | 34 / 31 | 3 / 0 | 13 / 0 |

Fields increased the all-four count from 25 to 30 compared with Paired.
It had three fewer correct blanks and 14 more correct text readings.
Of 47 normal readings correct under Fields, 13 became wrong when small.
All 13 still produced text.

## Do higher probabilities rank correct answers higher?

The **Averages** column shows the mean of the per-line token means /
mean of the per-line minima, weighting each line equally. **AUROCs** use
those two statistics in that order to rank an exact answer above a wrong
one. They do not estimate
the chance that a particular answer is correct. For Base on blanks, the
mean-score AUROC was only 0.0781. Stock v1 had no correct blanks, so
neither statistic had two classes to compare.

| Input | Model | Lines | Exact | Empty | Capped | Averages | AUROCs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Print | Base | 128 | 113 | 0 | 0 | 0.9935 / 0.9329 | 0.9941 / 0.9888 |
| Print | v1 | 128 | 96 | 0 | 0 | 0.9882 / 0.8292 | 0.8981 / 0.8167 |
| Print | Paired | 128 | 91 | 0 | 0 | 0.9818 / 0.8147 | 0.9795 / 0.9605 |
| Print | Fields | 128 | 96 | 0 | 0 | 0.9865 / 0.8432 | 0.9746 / 0.9443 |
| BN | Base | 499 | 137 | 0 | 0 | 0.8408 / 0.3983 | 0.9194 / 0.9118 |
| BN | v1 | 499 | 311 | 0 | 0 | 0.9683 / 0.7145 | 0.8904 / 0.8741 |
| BN | Paired | 499 | 313 | 0 | 0 | 0.9696 / 0.7149 | 0.8654 / 0.8482 |
| BN | Fields | 499 | 312 | 0 | 0 | 0.9697 / 0.7180 | 0.8671 / 0.8520 |
| BPS | Base | 401 | 25 | 0 | 0 | 0.7442 / 0.3345 | 0.8996 / 0.8905 |
| BPS | v1 | 401 | 8 | 0 | 7 | 0.7742 / 0.3743 | 0.6864 / 0.7459 |
| BPS | Paired | 401 | 273 | 0 | 0 | 0.9714 / 0.7812 | 0.8721 / 0.8823 |
| BPS | Fields | 401 | 268 | 0 | 0 | 0.9714 / 0.7820 | 0.8824 / 0.9037 |
| Contrast+ | Base | 144 | 117 | 0 | 0 | 0.8855 / 0.7754 | 0.9702 / 0.9535 |
| Contrast+ | v1 | 144 | 81 | 0 | 1 | 0.7529 / 0.5746 | 0.9904 / 0.9618 |
| Contrast+ | Paired | 144 | 111 | 13 | 0 | 0.9207 / 0.8617 | 0.8911 / 0.8397 |
| Contrast+ | Fields | 144 | 125 | 0 | 0 | 0.9830 / 0.9564 | 0.8699 / 0.8173 |
| Blank | Base | 48 | 8 | 8 | 0 | 0.5664 / 0.3413 | 0.0781 / 0.6719 |
| Blank | v1 | 48 | 0 | 0 | 0 | 0.4280 / 0.0815 | — / — |
| Blank | Paired | 48 | 45 | 45 | 0 | 0.8965 / 0.8768 | 0.9111 / 0.9556 |
| Blank | Fields | 48 | 42 | 42 | 0 | 0.9177 / 0.8794 | 0.9762 / 0.9841 |

<details>
<summary>Probabilities and exactness within the three text conditions</summary>

| Input | Model | Lines | Exact | Empty | Capped | Averages | AUROCs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal | Base | 48 | 42 | 0 | 0 | 0.9270 / 0.8510 | 0.9802 / 0.9762 |
| Normal | v1 | 48 | 30 | 0 | 0 | 0.8098 / 0.6659 | 1.0000 / 0.9463 |
| Normal | Paired | 48 | 43 | 3 | 0 | 0.9552 / 0.9161 | 0.9488 / 0.8419 |
| Normal | Fields | 48 | 47 | 0 | 0 | 0.9957 / 0.9851 | 0.8298 / 0.7660 |
| Faint | Base | 48 | 37 | 0 | 0 | 0.8819 / 0.7638 | 0.9509 / 0.9656 |
| Faint | v1 | 48 | 29 | 0 | 0 | 0.7602 / 0.5702 | 0.9873 / 0.9456 |
| Faint | Paired | 48 | 38 | 3 | 0 | 0.9209 / 0.8503 | 0.8553 / 0.8316 |
| Faint | Fields | 48 | 44 | 0 | 0 | 0.9858 / 0.9609 | 0.8352 / 0.8068 |
| Small | Base | 48 | 38 | 0 | 0 | 0.8474 / 0.7113 | 0.9789 / 0.9211 |
| Small | v1 | 48 | 22 | 0 | 1 | 0.6887 / 0.4876 | 0.9895 / 0.9843 |
| Small | Paired | 48 | 30 | 7 | 0 | 0.8859 / 0.8186 | 0.8889 / 0.8241 |
| Small | Fields | 48 | 34 | 0 | 0 | 0.9676 / 0.9232 | 0.8592 / 0.7962 |

</details>

### Answer length changes the retained mix

On BN at 0.90, stock v1 retained 58 of 86 responses with 2–16 tokens
and 104 of 413 with 17–64 tokens. On BPS, Paired retained 116 of 202
and 58 of 199 respectively. Long responses offer more opportunities
for one low probability. Their underlying difficulty also differs.
Short responses include confident mistakes and omissions.

<details>
<summary>All 42 nonempty length groups across the 20 populations</summary>

Every count pair shows **lines / wrong**. Within a length group the
first column of counts gives the coverage denominator. The retained
count at each cutoff gives the risk denominator. Averages and AUROCs
again give mean / minimum. All other length groups are empty. The
single-token groups contain only EOS. The seven long v1 BPS responses
and the one long v1 Contrast+ response are the eight caps.

| Input | Model | Tokens | No filter | Averages | AUROCs | ≥ 0.50 | ≥ 0.90 | ≥ 0.99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Print | Base | 2–16 | 32 / 0 | 0.9997 / 0.9982 | — / — | 32 / 0 | 32 / 0 | 32 / 0 |
| Print | Base | 17–64 | 96 / 15 | 0.9915 / 0.9111 | 0.9918 / 0.9844 | 91 / 11 | 75 / 0 | 37 / 0 |
| Print | v1 | 2–16 | 32 / 0 | 0.9997 / 0.9978 | — / — | 32 / 0 | 32 / 0 | 32 / 0 |
| Print | v1 | 17–64 | 96 / 32 | 0.9844 / 0.7730 | 0.8472 / 0.7251 | 93 / 30 | 24 / 4 | 0 / 0 |
| Print | Paired | 2–16 | 33 / 1 | 0.9984 / 0.9826 | 1.0000 / 1.0000 | 33 / 1 | 32 / 0 | 32 / 0 |
| Print | Paired | 17–64 | 95 / 36 | 0.9761 / 0.7564 | 0.9675 / 0.9383 | 80 / 22 | 44 / 1 | 6 / 0 |
| Print | Fields | 2–16 | 32 / 0 | 0.9994 / 0.9956 | — / — | 32 / 0 | 32 / 0 | 32 / 0 |
| Print | Fields | 17–64 | 96 / 32 | 0.9822 / 0.7924 | 0.9619 / 0.9165 | 86 / 22 | 45 / 2 | 6 / 0 |
| BN | Base | 2–16 | 83 / 29 | 0.9114 / 0.6575 | 0.9010 / 0.8742 | 63 / 12 | 17 / 1 | 3 / 0 |
| BN | Base | 17–64 | 416 / 333 | 0.8267 / 0.3466 | 0.9140 / 0.8925 | 97 / 39 | 3 / 0 | 0 / 0 |
| BN | v1 | 2–16 | 86 / 12 | 0.9750 / 0.8629 | 0.8953 / 0.9065 | 79 / 7 | 58 / 1 | 11 / 0 |
| BN | v1 | 17–64 | 413 / 176 | 0.9669 / 0.6836 | 0.8853 / 0.8574 | 312 / 89 | 104 / 10 | 9 / 0 |
| BN | Paired | 2–16 | 83 / 11 | 0.9781 / 0.8630 | 0.8232 / 0.8308 | 78 / 7 | 57 / 3 | 12 / 0 |
| BN | Paired | 17–64 | 416 / 175 | 0.9679 / 0.6854 | 0.8656 / 0.8310 | 318 / 98 | 104 / 11 | 6 / 0 |
| BN | Fields | 2–16 | 84 / 11 | 0.9748 / 0.8548 | 0.8394 / 0.8431 | 78 / 6 | 56 / 3 | 14 / 0 |
| BN | Fields | 17–64 | 415 / 176 | 0.9686 / 0.6904 | 0.8686 / 0.8367 | 319 / 97 | 103 / 11 | 6 / 0 |
| BPS | Base | 2–16 | 203 / 181 | 0.7635 / 0.4008 | 0.8870 / 0.8292 | 61 / 43 | 1 / 1 | 0 / 0 |
| BPS | Base | 17–64 | 196 / 193 | 0.7259 / 0.2678 | 0.9499 / 0.9516 | 17 / 15 | 0 / 0 | 0 / 0 |
| BPS | Base | 65–256 | 2 / 2 | 0.5836 / 0.1370 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| BPS | v1 | 2–16 | 213 / 205 | 0.7847 / 0.4484 | 0.6463 / 0.6451 | 80 / 75 | 15 / 15 | 0 / 0 |
| BPS | v1 | 17–64 | 181 / 181 | 0.7577 / 0.2892 | — / — | 18 / 18 | 0 / 0 | 0 / 0 |
| BPS | v1 | 65–256 | 7 / 7 | 0.8802 / 0.3200 | — / — | 1 / 1 | 0 / 0 | 0 / 0 |
| BPS | Paired | 2–16 | 202 / 41 | 0.9732 / 0.8450 | 0.8755 / 0.8843 | 186 / 29 | 116 / 5 | 47 / 0 |
| BPS | Paired | 17–64 | 199 / 87 | 0.9696 / 0.7166 | 0.8840 / 0.8636 | 163 / 56 | 58 / 3 | 12 / 1 |
| BPS | Fields | 2–16 | 202 / 42 | 0.9738 / 0.8514 | 0.8827 / 0.8818 | 192 / 33 | 113 / 5 | 49 / 0 |
| BPS | Fields | 17–64 | 199 / 91 | 0.9689 / 0.7116 | 0.8926 / 0.9017 | 164 / 58 | 57 / 3 | 12 / 0 |
| Contrast+ | Base | 2–16 | 144 / 27 | 0.8855 / 0.7754 | 0.9702 / 0.9535 | 110 / 2 | 89 / 0 | 37 / 0 |
| Contrast+ | v1 | 2–16 | 142 / 61 | 0.7541 / 0.5810 | 0.9917 / 0.9605 | 84 / 11 | 32 / 0 | 7 / 0 |
| Contrast+ | v1 | 17–64 | 1 / 1 | 0.5092 / 0.1046 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Contrast+ | v1 | 65–256 | 1 / 1 | 0.8249 / 0.1293 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Contrast+ | Paired | 1 | 13 / 13 | 0.6884 / 0.6884 | — / — | 11 / 11 | 3 / 3 | 0 / 0 |
| Contrast+ | Paired | 2–16 | 130 / 19 | 0.9460 / 0.8838 | 0.8483 / 0.8217 | 123 / 15 | 90 / 7 | 27 / 0 |
| Contrast+ | Paired | 17–64 | 1 / 1 | 0.6448 / 0.2416 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Contrast+ | Fields | 2–16 | 144 / 19 | 0.9830 / 0.9564 | 0.8699 / 0.8173 | 142 / 17 | 127 / 12 | 86 / 4 |
| Blank | Base | 1 | 8 / 0 | 0.3051 / 0.3051 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Blank | Base | 2–16 | 40 / 40 | 0.6187 / 0.3485 | — / — | 8 / 8 | 8 / 8 | 0 / 0 |
| Blank | v1 | 2–16 | 21 / 21 | 0.3614 / 0.0924 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Blank | v1 | 17–64 | 27 / 27 | 0.4797 / 0.0731 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Blank | Paired | 1 | 45 / 0 | 0.9232 / 0.9232 | — / — | 41 / 0 | 40 / 0 | 39 / 0 |
| Blank | Paired | 2–16 | 3 / 3 | 0.4960 / 0.1801 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |
| Blank | Fields | 1 | 42 / 0 | 0.9729 / 0.9729 | — / — | 41 / 0 | 40 / 0 | 35 / 0 |
| Blank | Fields | 2–16 | 6 / 6 | 0.5314 / 0.2245 | — / — | 0 / 0 | 0 / 0 | 0 / 0 |

</details>

## Verification and limits

The runner was pinned at `11babf5` and the metrics at `42d5f6d`.
All 16 observed runs matched their original readings exactly. Across
**4,880 paired readings** the raw text, trimmed text, prompt and output
token counts, image order and cap flags agreed. Each pair used the same
L40S and model identity. The complete experiment used two L40S devices.
The checks covered 616 measured batches per side and 87,711 observed
generated-token probabilities. The adapter digests, runtime versions,
ordered manifests, anonymous PNG or JPEG bytes, trace digests and
original benchmark hashes matched. The contrast render was regenerated
locally and matched byte for byte.

All saved reports reproduced. An independent calculation checked 112
groups including length slices, the 336 threshold summaries and 28 EOS
classifications. It counted positive-negative score comparisons directly
with half credit for ties. Neither calculation recovers unrecorded logits
or independently proves the probability distribution. The runner checks
greedy token identity before emitting the traces.

These are repeated measures on previously used development inputs.
The 4,880 readings span four models on the same 1,220 images. Matching
answers establishes parity for these runs only. A confidence policy would
need separate prospective testing, including script and value errors,
empty responses and misses of actual writing. No action threshold,
calibration, word-level location or release decision follows from this test.

## Development protocol · 17 December 2026

Compare `base`, `v1`, `paired10-v1-full` and `fields11-v1-full` separately
on the [verified development inputs](OCR-VERIFIED-TRAINING.md) and
[matched fields](OCR-FIELD-CONTRAST.md). Keep the same image order, model
revision, adapter, `OCR:` prompt, BF16, ordinary cache, greedy decoding,
batch eight, seed 42 and 256-token cap. Each observed run needs its own
uninstrumented reference. Reject the pair if verification fails, including
any difference in raw or trimmed answers, token counts or truncation.
Keep raw predictions and scores private.

| Input | Text-bearing images | Blanks | Normalize both strings with |
| --- | ---: | ---: | --- |
| `print` | 128 | 0 | [gcer.norm](../eval/gcer.py) |
| `bn` | 499 | 0 | [hw_score.hn](../eval/hw_score.py) |
| `bps` | 401 | 0 | `hw_score.hn` |
| `contrast` | 144 | 48 | `gcer.norm` |

The [paired runner](../eval/token_runs.py) at `11babf5` verifies the frozen
development inputs. The [diagnostic](../eval/token_diagnostic.py)
also regenerates the anonymous contrast
images locally with [field_contrast.build](../eval/field_contrast.py),
checks the ordered manifest hash and joins every record before scoring.
Use the same Python 3.12, Pillow 10.2.0, RAQM and pinned Noto font as
the original render. Run each pair from the repository root.

```sh
python3 -B eval/token_runs.py "$TAG" "$KIND" "$DATA" "$ORIGINAL" "$OBSERVED"
```

The arguments select one of the four models and one input in the table,
followed by the original input directory and the two completed runs.
The runner calls `metrics(rows, kind)` only after the parity check.

## Line correctness and selective risk

* The target is one for an **uncapped exact** normalized reading and zero
  otherwise. An empty reading fails on text. On a blank, only an uncapped
  empty reading succeeds. Count empty and EOS-only answers separately.
  A stop token at step 256 completes the line. A missing stop token at
  step 256 counts as an error even if the strings match.
* Take the arithmetic mean and minimum of the conditional probabilities
  of the generated tokens through the first end-of-sequence token (EOS)
  inclusive. Exclude padding and prompts. Keep all 256 scores on a cap.
  Average these two statistics across lines with equal line weights.
  For each statistic report AUROC with higher scores favoring exactness.
  Give equal scores half credit, without rounding. Return `null` when
  either class is missing or a rate has a zero denominator.
* Retain a line when its minimum probability is at least **0.50, 0.90
  or 0.99**. Apply each cutoff alone, including empty and capped answers.
  Coverage is the retained fraction. Risk is the fraction wrong among
  retained lines. Report counts retained, wrong, wrong with text, empty,
  capped and affected by digit errors. Keep blanks separate throughout.
* On references with decimal digits, compare the ordered digits after
  dropping all other characters. Count a script-only change if the symbols
  differ but the per-digit decimal values agree. A missing leading zero
  or complete omission changes the values. Count invented digits on
  digit-free references separately. These checks ignore separators.
* Split each population by generated length, including EOS when present,
  into 1, 2–16, 17–64 and 65–256 tokens. Longer responses have more
  chances for a low minimum. Length also varies with model errors.

## Blank detection

Use the probability of EOS at step one, even when another token wins.
The source blank is class one. Report AUROC, mean squared probability
error (Brier score), and true and false positives and negatives at
**EOS probability ≥ 0.50**. A greedy EOS can win below that cutoff.
On sets containing only text, the Brier score is the mean squared EOS
probability and AUROC is undefined.

For contrast, compare all 48 blanks to all 144 text images, then to each
48-image condition separately. The same blanks recur in each comparison.
Report normal, faint and small readings separately, including fields read
exactly alongside a correct blank and losses to error or omission among
normal exact readings. Count groups with all four answers correct. Repeated
backgrounds, values and writer folders limit generalization.

These fixed diagnostics measure association on reused development sets.
Do not tune thresholds or infer calibrated accuracy, word locations,
Reader confidence or readiness to serve. Exercise the scorer offline with
`python3 -B -m unittest discover -s eval -p test_token_diagnostic.py`.
