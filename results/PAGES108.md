# Pages 108 · how much blur the printed reader tolerates

**Keep the current models and routes.** On the 48
[Pages 104](PAGES104.md) pages the frozen scratch reader held 99.10%
of words and 406 of 408 numbers up to a Gaussian blur of 0.8 pixels.
At 1.0 pixel it kept 96.19% of words but only 12 complete pages, and
27 pages carried a silent numeric error. At 1.6 pixels fewer than half
the words were exact. Numbers failed before words, and the first
failure was a comma read as a full stop.

The [protocol](PAGES108-PROTOCOL.md) fixed the six radii and the size
bands before any capture was rendered. The panel was locked before the
single read on 19 December 2026. Nothing was rerun.

## Result

| Blur radius in pixels | Lines found by Reader | Words exact and in position | Complete pages | Numeric words exact | Pages with a silent numeric error |
| --- | --- | --- | --- | --- | --- |
| None, the original | 540 of 540 | 1,881 of 1,889 (99.58%) | 41 of 48 | 408 of 408 | 0 of 48 |
| 0.4 | 540 of 540 | 1,878 of 1,889 (99.42%) | 39 of 48 | 408 of 408 | 0 of 48 |
| 0.6 | 540 of 540 | 1,875 of 1,889 (99.26%) | 36 of 48 | 408 of 408 | 0 of 48 |
| 0.8 | 540 of 540 | 1,872 of 1,889 (99.10%) | 34 of 48 | 406 of 408 | 2 of 48 |
| 1.0 | 540 of 540 | 1,817 of 1,889 (96.19%) | 12 of 48 | 370 of 408 | 27 of 48 |
| 1.2 | 540 of 540 | 1,672 of 1,889 (88.51%) | 6 of 48 | 335 of 408 | 35 of 48 |
| 1.6 | 540 of 540 | 891 of 1,889 (47.17%) | 0 of 48 | 221 of 408 | 40 of 48 |

Resampling pages gives 95% intervals for words of 98.72–99.49% at 0.8,
95.32–97.03% at 1.0, 84.65–92.11% at 1.2 and 40.45–54.50% at 1.6, and
for silent pages of 0.00–10.42%, 41.67–70.83%, 60.42–85.42% and
72.92–93.75%. No page was withheld at preparation. Referrals are zero
by construction. At the stage Reader
covered every line in every arm and split, merged or added none.

| Blur radius | Words lost and gained against the original | Lines lost and gained | Complete pages lost and gained | Digit sequences lost and gained | Words not located | Extra words emitted |
| --- | --- | --- | --- | --- | --- | --- |
| 0.4 | 3 and 0 | 3 and 0 | 2 and 0 | 0 and 0 | 0 | 0 |
| 0.6 | 6 and 0 | 6 and 0 | 5 and 0 | 0 and 0 | 0 | 0 |
| 0.8 | 10 and 1 | 10 and 1 | 8 and 1 | 0 and 0 | 0 | 0 |
| 1.0 | 65 and 1 | 61 and 1 | 30 and 1 | 7 and 0 | 0 | 0 |
| 1.2 | 211 and 2 | 155 and 2 | 36 and 1 | 34 and 0 | 16 | 48 |
| 1.6 | 990 and 0 | 417 and 0 | 41 and 0 | 147 and 0 | 41 | 143 |

A digit sequence counts only the digits of a numeric word in order. A
comma read as a full stop loses the exact word and keeps the sequence.

| Cause of a silent numeric error | 0.8 | 1.0 | 1.2 | 1.6 |
| --- | --- | --- | --- | --- |
| Numeric words with a silent error, of 408 | 2 | 38 | 73 | 187 |
| Decimal mark changed | 2 | 31 | 45 | 67 |
| Digit sequence changed | 0 | 7 | 34 | 147 |
| Number split | 0 | 0 | 20 | 53 |
| Number not located | 0 | 0 | 16 | 40 |
| Zero gained or lost | 0 | 1 | 3 | 19 |
| Sign or mark changed | 0 | 0 | 0 | 25 |
| Digit read as a letter | 0 | 0 | 1 | 17 |
| Extra numeric words emitted | 0 | 0 | 46 | 220 |

One word can have more than one cause. No arm below 0.8 had any.

| Blur radius | Words exact, type of 26 to 29 pixels, of 901 | 30 to 33 pixels, of 880 | 34 to 40 pixels, of 108 |
| --- | --- | --- | --- |
| None | 898 | 875 | 108 |
| 0.4 | 895 | 875 | 108 |
| 0.6 | 892 | 875 | 108 |
| 0.8 | 888 | 876 | 108 |
| 1.0 | 855 | 855 | 107 |
| 1.2 | 744 | 823 | 105 |
| 1.6 | 244 | 555 | 92 |

| Blur radius | Words exact, sans regular, of 472 | Sans bold, of 465 | Serif regular, of 479 | Serif bold, of 473 |
| --- | --- | --- | --- | --- |
| None | 468 | 462 | 479 | 472 |
| 0.4 | 465 | 462 | 479 | 472 |
| 0.6 | 464 | 462 | 479 | 470 |
| 0.8 | 464 | 461 | 476 | 471 |
| 1.0 | 464 | 447 | 446 | 460 |
| 1.2 | 455 | 430 | 358 | 429 |
| 1.6 | 315 | 232 | 148 | 196 |

| Blur radius | Words, memo, of 388 | Ledger, of 362 | Form, of 430 | Dense, of 709 | Complete pages, memo | Ledger | Form | Dense |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| None | 384 | 361 | 430 | 706 | 9 | 11 | 12 | 9 |
| 0.4 | 384 | 361 | 428 | 705 | 9 | 11 | 10 | 9 |
| 0.6 | 384 | 361 | 428 | 702 | 9 | 11 | 10 | 6 |
| 0.8 | 385 | 361 | 428 | 698 | 10 | 11 | 10 | 3 |
| 1.0 | 373 | 353 | 418 | 673 | 4 | 5 | 3 | 0 |
| 1.2 | 360 | 339 | 399 | 574 | 2 | 3 | 1 | 0 |
| 1.6 | 241 | 244 | 231 | 175 | 0 | 0 | 0 | 0 |

**Content validation.** It accepted every page observation up to 1.2
pixels. At 1.6 it rejected five of the 48 pages for an empty word.
With those five withheld, 836 words and 215 numbers were exact and 40
pages still carried a silent numeric error. All other figures in this
report are the raw reading.

**The controls repeated.** By a script comparison of the score files,
every count of the original arm equals Pages 104 and every count at
1.2 pixels equals the `blur` arm of [Pages 107](PAGES107.md), on
identical crops.

## What went wrong

* **Commas.** A comma was read as a full stop twice at 0.8 pixel, 31
  times at 1.0, 42 times at 1.2 and 49 times at 1.6. It is the first
  numeric failure. A caller that takes the comma as a thousands
  separator would take the result as a decimal point.
* **Digits.** Bengali ৩ was read as ০ eight times at 1.0 pixel, 13
  times at 1.2 and 28 times at 1.6. No other digit confusion appeared
  below 1.2.
* **Scores.** At 1.0 pixel 40 of the 72 wrong words had a raw word
  score of at least 0.95. At 0.4 pixel eight of 11 did.

## What this does and does not show

* On these pages the reader has a knee between 0.8 and 1.0 pixel of
  blur. Below it, each step cost about three words, and no number
  until two failed at 0.8. Above it, loss accelerates.
* Numbers fail first and silently. At 1.0 pixel 96% of words were
  still exact, every line was found and every page validated, while
  31 commas had become full stops and 27 pages carried the error.
* Smaller type failed sooner, and serif regular failed sooner than
  sans regular. Sans regular was unchanged from 0.6 to 1.0 pixel while
  serif regular lost 30 words between 0.8 and 1.0.
* Content validation did not detect blur here. It rejected nothing
  until the reading had already collapsed.
* A radius in pixels means something only at this panel's type sizes.
  The size bands are confounded with layout. A Gaussian blur of a clean
  rendering is not defocus, motion or low resolution. These are six
  levels on 48 synthetic pages, read once.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 3,780 blind crops in 4.44 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages108.py` and `test_pages108.py`.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages108.py` | `2fb4c82d55f93f7d194b25fbd4b7163c372f7d565d1ebe470026cf32e133df80` |
| Stage lock | `a0335bd07ac5329ffe4d3b3007342436baa85a32a6acb93bc7cb03fa49a6d7a2` |
| Blind crop manifest | `e667b085b5255a11cbed8f1b7c0a2da01dda07b63582ecfb6d684873be3775ac` |
| Observer summary | `3443d94344a485b6ac504ed4878f2cbac252aa6acfd2803d0abf0127c608579d` |
| Raw score | `4c41639529cf4a0a341bd3981edd50d3f868f5af2f2e8acee9cc6d8443ce0f7d` |
| Score with content validation | `f8e3e29b8c48922c73b27fed3d3233a362c6472747e27c467e64d724c4b1ec14` |

An independent reviewer checked the harness before the lock and found
no wrong number, leak or protocol mismatch. Every figure in the result
tables was checked by script against the score files. After the read
an independent review of this report found no wrong number. The cause
rows and the withheld count it asked for were added and three
sentences narrowed. The notes under "What went wrong" come from a
private per-word listing.

## Open questions for a separate request

* Can a sharpness measure on the line crop, fixed in advance, refer a
  page before the knee is reached?
* Does the knee move with type size as a ratio, so that a rule can be
  stated in stroke widths and not pixels?
* Do the harder tokens of [Pages 105](PAGES105.md) fail at a lower blur?
