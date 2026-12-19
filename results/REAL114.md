# Real 114 · do the blur fits read real scans no worse than their controls

**The line was not met; the frozen reader stays.** On 693 scored
pages of real scanned Bangla books, summed over six seeds, the blur
fits read 30,918 fewer words (571,902 against 602,820), 819 fewer
numbers (14,831 against 15,650) and 127,102 fewer matched characters
than their controls — 5.1%, 5.2% and 2.9% below. One seed, 1219,
read 98 more words than its control and still lost numbers and
characters. The development hint — that the blur fits read real
scans slightly worse — held at five times the pages with a reviewed
scorer. The blur recipe does not transfer from generated pages to
real scans.

The [protocol](REAL114-PROTOCOL.md) fixed the question, the book
split, the pinned segmenter, the set-aside rule, the scorer, the
thirteen models and the lines before any test page was segmented. An
independent review checked the harness against the protocol before
the lock and found no gap. All thirteen models read the same 20,235
blind crops once on 19 December 2026. Nothing was refitted, rerun or
re-read. No fit is released or proposed to Reader.

## Result against the line fixed in advance

1,022 test pages were segmented; 329 were set aside by the fixed
rule (286 by line count, 40 by width, 3 by both) and are counted and
reported, not scored. The 693 scored pages gave 30,325 bands, 12
skipped fragments and 20,235 distinct blind crops. Every model is
scored against the same transcripts: 165,826 word tokens, 4,320
number tokens, 31,037 mark tokens and 872,033 characters.

| Seed | Words read, control | blur | Blur minus control | Numbers read, control | blur | Blur minus control | Characters matched, control | blur | Blur minus control |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1217 | 100,579 | 96,325 | -4,254 | 2,633 | 2,449 | -184 | 730,756 | 706,692 | -24,064 |
| 1218 | 101,152 | 92,808 | -8,344 | 2,601 | 2,406 | -195 | 736,582 | 708,644 | -27,938 |
| 1219 | 97,333 | 97,431 | +98 | 2,622 | 2,569 | -53 | 730,417 | 718,957 | -11,460 |
| 1220 | 100,118 | 95,232 | -4,886 | 2,612 | 2,473 | -139 | 734,409 | 717,824 | -16,585 |
| 1221 | 101,698 | 94,154 | -7,544 | 2,625 | 2,497 | -128 | 742,705 | 718,289 | -24,416 |
| 1222 | 101,940 | 95,952 | -5,988 | 2,557 | 2,437 | -120 | 732,452 | 709,813 | -22,639 |
| All six | 602,820 | 571,902 | -30,918 | 15,650 | 14,831 | -819 | 4,407,321 | 4,280,219 | -127,102 |

| Line | Needed | Found | Met |
| --- | --- | --- | --- |
| Words, all seeds | no net loss | 30,918 fewer | No |
| Numbers, all seeds | no net loss | 819 fewer | No |
| Characters matched, all seeds | no net loss | 127,102 fewer | No |

The script's summary rows:

| Verdict | words -30,918 | numbers -819 | chars -127,102 | line met: No |
| Pages | scored 693 | set aside: lines 286, width 40, both 3 |

## Every model on the scored pages

Out of 165,826 word tokens, 4,320 number tokens, 31,037 mark tokens
and 872,033 characters on 693 pages. A page counts as sound when
every one of its numbers was read exactly and the reading added no
number of its own.

| Model | Pages scored | Words read | Numbers read | Marks read | Characters matched | Sound pages |
| --- | --- | --- | --- | --- | --- | --- |
| Frozen `syllable-27` | 693 | 100,579 of 165,826 (60.65%) | 2,633 of 4,320 | 20,823 of 31,037 | 730,756 of 872,033 (83.80%) | 40 |
| `control-1217` | 693 | 100,579 of 165,826 (60.65%) | 2,633 of 4,320 | 20,823 of 31,037 | 730,756 of 872,033 (83.80%) | 40 |
| `blur-1217` | 693 | 96,325 of 165,826 (58.09%) | 2,449 of 4,320 | 20,546 of 31,037 | 706,692 of 872,033 (81.04%) | 18 |
| `control-1218` | 693 | 101,152 of 165,826 (61.00%) | 2,601 of 4,320 | 20,608 of 31,037 | 736,582 of 872,033 (84.47%) | 98 |
| `blur-1218` | 693 | 92,808 of 165,826 (55.97%) | 2,406 of 4,320 | 19,761 of 31,037 | 708,644 of 872,033 (81.26%) | 30 |
| `control-1219` | 693 | 97,333 of 165,826 (58.70%) | 2,622 of 4,320 | 20,657 of 31,037 | 730,417 of 872,033 (83.76%) | 76 |
| `blur-1219` | 693 | 97,431 of 165,826 (58.75%) | 2,569 of 4,320 | 20,392 of 31,037 | 718,957 of 872,033 (82.45%) | 23 |
| `control-1220` | 693 | 100,118 of 165,826 (60.38%) | 2,612 of 4,320 | 21,009 of 31,037 | 734,409 of 872,033 (84.22%) | 60 |
| `blur-1220` | 693 | 95,232 of 165,826 (57.43%) | 2,473 of 4,320 | 19,817 of 31,037 | 717,824 of 872,033 (82.32%) | 19 |
| `control-1221` | 693 | 101,698 of 165,826 (61.33%) | 2,625 of 4,320 | 20,836 of 31,037 | 742,705 of 872,033 (85.17%) | 36 |
| `blur-1221` | 693 | 94,154 of 165,826 (56.78%) | 2,497 of 4,320 | 20,155 of 31,037 | 718,289 of 872,033 (82.37%) | 24 |
| `control-1222` | 693 | 101,940 of 165,826 (61.47%) | 2,557 of 4,320 | 20,452 of 31,037 | 732,452 of 872,033 (83.99%) | 103 |
| `blur-1222` | 693 | 95,952 of 165,826 (57.86%) | 2,437 of 4,320 | 19,934 of 31,037 | 709,813 of 872,033 (81.40%) | 19 |

The frozen `syllable-27` and `control-1217` agree on every count:
control seed 1217 reproduced the frozen weights.

## By book, the frozen reader

Books are anonymised; the label mapping is a private run note. Per
book counts for all thirteen models are in the private score file.

| Book | Pages | Scored | Set aside | Words read | Numbers read |
| --- | --- | --- | --- | --- | --- |
| Book 01 | 16 | 16 | 0 | 2,366 of 3,152 (75.06%) | 10 of 17 |
| Book 02 | 18 | 18 | 0 | 3,212 of 4,435 (72.42%) | 110 of 134 |
| Book 03 | 16 | 16 | 0 | 3,405 of 4,379 (77.76%) | 1 of 17 |
| Book 04 | 20 | 20 | 0 | 2,726 of 3,984 (68.42%) | 166 of 198 |
| Book 05 | 31 | 31 | 0 | 3,960 of 5,081 (77.94%) | 402 of 458 |
| Book 06 | 14 | 11 | 3 | 1,927 of 2,570 (74.98%) | 145 of 364 |
| Book 07 | 21 | 20 | 1 | 3,160 of 4,479 (70.55%) | 48 of 142 |
| Book 08 | 16 | 10 | 6 | 2,056 of 2,414 (85.17%) | 55 of 85 |
| Book 09 | 68 | 12 | 56 | 1,890 of 3,644 (51.87%) | 13 of 31 |
| Book 10 | 45 | 39 | 6 | 4,941 of 8,171 (60.47%) | 206 of 296 |
| Book 11 | 28 | 20 | 8 | 1,765 of 5,598 (31.53%) | 122 of 218 |
| Book 12 | 27 | 27 | 0 | 3,227 of 6,192 (52.12%) | 81 of 168 |
| Book 13 | 19 | 7 | 12 | 1,365 of 1,594 (85.63%) | 36 of 53 |
| Book 14 | 30 | 18 | 12 | 826 of 3,020 (27.35%) | 35 of 80 |
| Book 15 | 36 | 23 | 13 | 4,610 of 5,474 (84.22%) | 195 of 263 |
| Book 16 | 66 | 34 | 32 | 4,542 of 10,099 (44.97%) | 89 of 182 |
| Book 17 | 57 | 11 | 46 | 920 of 2,038 (45.14%) | 32 of 52 |
| Book 18 | 27 | 22 | 5 | 2,804 of 6,016 (46.61%) | 169 of 290 |
| Book 19 | 20 | 20 | 0 | 2,810 of 6,056 (46.40%) | 140 of 203 |
| Book 20 | 16 | 16 | 0 | 2,450 of 4,833 (50.69%) | 11 of 16 |
| Book 21 | 27 | 27 | 0 | 5,443 of 6,879 (79.12%) | 30 of 32 |
| Book 22 | 28 | 6 | 22 | 532 of 585 (90.94%) | 6 of 8 |
| Book 23 | 20 | 2 | 18 | 7 of 8 (87.50%) | 0 of 1 |
| Book 24 | 19 | 19 | 0 | 4,271 of 4,828 (88.46%) | 22 of 23 |
| Book 25 | 19 | 19 | 0 | 2,183 of 5,854 (37.29%) | 10 of 46 |
| Book 26 | 22 | 21 | 1 | 2,957 of 3,898 (75.86%) | 69 of 78 |
| Book 27 | 18 | 17 | 1 | 1,222 of 2,861 (42.71%) | 12 of 24 |
| Book 28 | 49 | 16 | 33 | 2,644 of 4,545 (58.17%) | 16 of 17 |
| Book 29 | 21 | 21 | 0 | 3,567 of 8,767 (40.69%) | 21 of 21 |
| Book 30 | 15 | 14 | 1 | 2,636 of 3,477 (75.81%) | 33 of 45 |
| Book 31 | 40 | 3 | 37 | 386 of 889 (43.42%) | 9 of 19 |
| Book 32 | 10 | 0 | 10 | - | - |
| Book 33 | 21 | 17 | 4 | 2,474 of 3,317 (74.59%) | 162 of 349 |
| Book 34 | 22 | 20 | 2 | 2,737 of 3,810 (71.84%) | 95 of 267 |
| Book 35 | 20 | 20 | 0 | 2,331 of 3,454 (67.49%) | 30 of 44 |
| Book 36 | 16 | 16 | 0 | 546 of 2,122 (25.73%) | 10 of 10 |
| Book 37 | 27 | 27 | 0 | 4,920 of 5,100 (96.47%) | 4 of 27 |
| Book 38 | 20 | 20 | 0 | 4,387 of 6,741 (65.08%) | 22 of 23 |
| Book 39 | 17 | 17 | 0 | 2,374 of 5,462 (43.46%) | 16 of 19 |

## What this shows

* **The blur fits read real scans worse, and consistently.** Five
  of the six seeds lost 2.6 to 5.0 points of word tokens to their
  controls; the sixth, seed 1219, was level on words (+98) and still
  lost 53 numbers and 11,460 matched characters. Every seed lost
  numbers and characters. Over the six seeds the deficits were 5.1%
  of words, 5.2% of numbers and 2.9% of matched characters.
* **The development hint held.** On the six development books an
  unreviewed quick score already put the blur fits below their
  controls; here, with the reviewed scorer and 693 pages, the same
  direction appears in every seed's numbers and characters.
* **Real scans are hard for every model.** The frozen reader read
  60.65% of word tokens; books range from 25.73% to 96.47%. These
  typefaces are not the reader's training typefaces, so this
  measures typeface transfer as well as real-scan optics.
* **Numbers fail independently of words.** One book read 77.76% of
  its words but 1 of its 17 numbers; another read 40.69% of words
  and every one of its 21 numbers; a third read 96.47% of words and
  4 of 27 numbers. A word score alone would hide this.
* **Sound pages are rare for every model.** Between 18 and 103 of
  693 pages had every number exact with no extra number; the
  controls held 36 to 103 and the blur fits 18 to 30.
* **Control seed 1217 reproduced the frozen weights** on real scans
  too: every count identical to `syllable-27`.

## What this does not show

* That blur training is bad in general. On the generated blurred
  pages of [Sharp 113](SHARP113.md) the same fits halved the pages
  with a numeric error. The domains differ: real optics, unfamiliar
  typefaces, real transcripts, no synthetic blur.
* That no recipe could pass the line. One recipe, six seeds, and
  the line was fixed for this question before any read.
* Anything about the pages a blur measure calls soft. That was not
  a line of this protocol; it needs a blur measure applied to real
  scans, a question of its own.
* The share of capture versus typeface. The books' typefaces differ
  from the reader's training typefaces, so typeface transfer is
  confounded with real-scan optics; the owner's scan-and-photo
  package would separate them.
* Anything about position. Scoring is text only: a word read in the
  wrong place is invisible here, and the transcripts' spacing around
  punctuation was not verified against the printed page.

## Reproduction and private files

Keep the staged crops, ledger, runs and scores owner-only outside
Git. Stage, verify and score with `eval/real114.py` under the
benchmark environment (OpenCV 5.1.0); read on the reserved L40S in
a network-disabled docker process with the card idle before and
after; each read took 42 to 44 seconds for 20,235 crops. The
thirteen runs are listed by summary digest in the private run notes.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/real114.py` | `a1c1f87e08e359e3814c0b4e4a3426348933af5d4cdc00694558707ce361e722` |
| Test lock (stage and verify agree) | `a461ee0471cea64aeaec25d6a92169c4668505a6fec81dfd39a5ad37fe8f156f` |
| Blind crop manifest | `9f5a889b8d3552c7481f949eb6fd28d5fd7a771cb26926253ccdd7f61a1b57cd` |
| Page ledger | `f98fcb325c3d9d5e8896180748931bdd2397413f77f6d414d75d955624440d00` |
| Model lock | `81e1228c2d0ada6a851321d8961a9c5e086c03b77a61fbb846d1f94837592bfe` |
| Score | `ca681d169f38e533706ac425bab3c46cef3e59c110aee555678c8067462039bc` |

An independent reviewer checked the harness against the protocol
before the lock and found no gap: all seven lettered checks were
`OK`, with two caveats on record — the unlocked `crops` tool cannot
bind a run, and "segmented bands" means kept bands, which the
protocol now states. Every figure in the tables above was printed
by the private table script from the score file and checked against
this report by script. After the scoring an independent review of
this report checked it against a plain-text extract of the score
file: every table identical to the extract, and the in-sample
labelling, the set-aside accounting, the absence of leaks and the
verdict logic all `OK`. It caught one wrong prose range — the
controls' sound-page minimum, 36 not 40 — which was corrected
here.

## Open questions for a separate request

* Does the blur gain appear on the pages a blur measure calls soft?
* Why do the blur fits lose words on real scans — the letter-case
  pattern of Sharp 113, word boundaries, or the segmenter's bands?
* Prep 115: the Reader's page preparation on real scans, as its own
  short study.
* The owner's scan-and-photo package, to separate capture from
  typeface on known text.