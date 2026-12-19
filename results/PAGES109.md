# Pages 109 · referring blurred pages by a sharpness measure

**Keep the current models and routes. The rule is not ready to adopt.**
On 48 new pages a sharpness measure fixed in advance referred every
page blurred by 1.1 or 1.3 pixels, which covered all 69 pages with a
numeric error there, and referred none of the 288 sharp, compressed,
noisy, scanned or lightly blurred pages. At 0.9 pixel, where numbers
start to fail, it caught three of 15 pages with a numeric error. The
measure reads bold type as less sharp than regular type at the same
blur, while regular type is what fails first.

The [protocol](PAGES109-PROTOCOL.md) fixed the measure and its
threshold from the Pages 107 and 108 crops before this panel was
rendered. Each page's referral was locked in the stage before the
single read on 19 December 2026. Nothing was rerun.

## Result

| Arm | Page sharpness, lowest, median, highest | Pages referred | Pages with a numeric error | of those referred | Pages without one referred | of those complete | Pages with a silent numeric error under the rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 913, 941, 962 | 0 of 48 | 1 | 0 | 0 | 0 | 1 |
| `blur05` | 703.5, 760.25, 808 | 0 of 48 | 1 | 0 | 0 | 0 | 1 |
| `blur07` | 566.5, 625, 688 | 0 of 48 | 1 | 0 | 0 | 0 | 1 |
| `blur09` | 451, 503.5, 557.5 | 24 of 48 | 15 | 3 | 21 | 14 | 12 |
| `blur11` | 366, 417.25, 466.5 | 48 of 48 | 31 | 31 | 17 | 10 | 0 |
| `blur13` | 315, 359.5, 396.5 | 48 of 48 | 38 | 38 | 10 | 6 | 0 |
| `jpeg48` | 897.5, 937, 964 | 0 of 48 | 1 | 0 | 0 | 0 | 1 |
| `noise` | 922.5, 952, 972 | 0 of 48 | 1 | 0 | 0 | 0 | 1 |
| `scan` | 548, 619, 693 | 0 of 48 | 7 | 0 | 0 | 0 | 7 |

The threshold is 503. With no rule every page with a numeric error is
a silent one, so the fourth column is also the silent page count under
no rule. Over all 432 page observations, 96 had a numeric
error. The rule referred 72 of them and missed 24. It referred 48 of
the 336 pages without one, 30 of which were complete. A page with a
numeric error had lower sharpness than a page without one with
probability 0.89.

| Arm | Words exact and in position | Complete pages | Complete pages with no referral under the rule | Numeric words exact | Silent numeric words, no rule | Silent numeric words, rule |
| --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 1,920 of 1,930 (99.48%) | 41 of 48 | 41 of 48 | 407 of 408 | 1 | 1 |
| `blur05` | 1,915 of 1,930 (99.22%) | 37 of 48 | 37 of 48 | 407 of 408 | 1 | 1 |
| `blur07` | 1,912 of 1,930 (99.07%) | 35 of 48 | 35 of 48 | 407 of 408 | 1 | 1 |
| `blur09` | 1,892 of 1,930 (98.03%) | 23 of 48 | 9 of 48 | 389 of 408 | 19 | 16 |
| `blur11` | 1,795 of 1,930 (93.01%) | 10 of 48 | 0 of 48 | 348 of 408 | 60 | 0 |
| `blur13` | 1,576 of 1,930 (81.66%) | 6 of 48 | 0 of 48 | 305 of 408 | 103 | 0 |
| `jpeg48` | 1,920 of 1,930 (99.48%) | 41 of 48 | 41 of 48 | 407 of 408 | 1 | 1 |
| `noise` | 1,921 of 1,930 (99.53%) | 42 of 48 | 42 of 48 | 407 of 408 | 1 | 1 |
| `scan` | 1,883 of 1,930 (97.56%) | 23 of 48 | 23 of 48 | 401 of 408 | 7 | 7 |

Resampling pages gives 95% intervals for silent pages at 0.9 pixel of
18.75–43.75% with no rule and 12.50–37.50% with it, and in the `scan`
arm of 6.25–25.00% either way. Reader found all 540 lines in every arm
and split, merged or added none. No page was withheld. Content
validation accepted all 432 page observations and changed no count.

## What went wrong

* **The knee.** At 0.9 pixel the measure split the pages by weight and
  not by damage. All 24 bold pages fell below the threshold, with a
  median sharpness of 455 in sans and 476 in serif. All 24 regular
  pages stayed above it, at 551 and 542. Nine of the 12 serif regular
  pages had a numeric error and none was referred. Three of the 24
  bold pages had one.
* **The scan arm.** Its blur of 0.8 pixel sits below the threshold by
  design, so none of its seven pages with a numeric error was
  referred. All seven were in regular weight.
* **A clean-page error.** One Bengali identifier on a sans regular
  form page was split into two words in the original and in every
  other arm. [Pages 104](PAGES104.md) had no such error on its 408
  numbers. It is the one numeric error in each sharp arm.

## What this does and does not show

* A threshold on this measure separates clearly blurred pages from
  sharp ones, and compression, noise and weak contrast did not trip
  it. That part carried over from the development crops to new pages
  and new blur strengths.
* It does not protect the knee. The pages that need a referral first
  are regular-weight pages, and this measure scores them as sharper
  than bold pages at the same blur. A measure for the knee would have
  to account for stroke weight, or be judged per typeface.
* The pooled probability of 0.89 mostly reflects the gap between the
  heavily blurred arms and the sharp ones. It says little about pages
  near the threshold.
* The units belong to this panel's type sizes, page size and
  typefaces. Half the arms sit near the knee by design, so the referral
  rate says nothing about real review load. A referral here is a
  computed label. Easy single-script numbers, synthetic blur, one read.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 4,860 blind crops in 6.05 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages109.py` and `test_pages109.py`.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages109.py` | `ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752` |
| Stage lock | `11dd71ea1bf5780c8ba26cef6b4c766abfce210f37b56dd4b18d70b1fd417d22` |
| Blind crop manifest | `0cabcc522c629fd7395dbcac9b1b826bb882cf1ad8a638c429824ff8c811d351` |
| Observer summary | `a8da8470f109c2397ea5e1db49c6bc5ebe522335f09fbfbace74b9af829c8e8a` |
| Raw score | `16207746b4c328f855ac6d3920055c9e3aaf699d87c9aee140fd16aac23541b9` |
| Score with content validation | `7855a0d4e44d81c2bfc830e9a1fe057a97bdce88b0f0d40b5fddc196bc441dba` |

An independent reviewer checked the harness before the lock and found
no wrong number, leak or protocol mismatch. The two edge cases it
raised were written into the protocol before staging. Neither arose.
No crop had zero span and no page was withheld. Every figure in the
result tables was checked by script against the score files. After
the read an independent review of this report found no wrong number,
overclaim or inconsistency. The column it asked for was added. The notes
under "What went wrong" come from a private per-page listing.

## Open questions for a separate request

* Does dividing the measure by an estimate of stroke width, or judging
  it against the same typeface, make it track damage at the knee?
* Is a per-line referral, on the lines that carry numbers, better than
  a page-wide one?
* Why was one clean identifier split, and how often does that happen
  on new pages?
