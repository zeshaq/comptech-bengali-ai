# Sharp 113 · does blur training cost words on sharp pages

**The blur recipe met all three lines fixed in advance. It is worth a
test on real scans, and nothing more. Keep the frozen reader until
then.** On 96 new sharp pages with 1,174 word forms, six blur fits
read 67 fewer ordinary words than their six controls out of 54,846,
against a limit of 137, and one more sharp number. On the blurred
copies their pages with a numeric error fell from 143 to 15, and at
least halved in every seed. The cost that remains is small and
specific: the blur fits confuse the case of letters whose capital and
small shapes match.

The [protocol](SHARP113-PROTOCOL.md) fixed the panel, the six new
fits and the three lines before any new fit. The panel was locked
before training, and all twelve fits were listed in a model lock
before any page was read. Each of the thirteen models read the same
4,320 blind crops once on 19 December 2026. Nothing was refitted or
rerun. No fit is released or proposed to Reader.

## Result against the three lines fixed in advance

| Seed | Sharp ordinary words exact, control | blur | Lost by the blur fit | Sharp numeric words exact, control | blur | `blur095` pages with a numeric error, control | blur | At most half |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1217 | 9,070 | 9,077 | -7 | 2,447 | 2,447 | 36 | 2 | Yes |
| 1218 | 9,089 | 9,059 | 30 | 2,448 | 2,448 | 16 | 0 | Yes |
| 1219 | 9,056 | 9,060 | -4 | 2,448 | 2,448 | 36 | 6 | Yes |
| 1220 | 9,080 | 9,060 | 20 | 2,446 | 2,447 | 18 | 0 | Yes |
| 1221 | 9,079 | 9,042 | 37 | 2,448 | 2,448 | 23 | 6 | Yes |
| 1222 | 9,067 | 9,076 | -9 | 2,448 | 2,448 | 14 | 1 | Yes |
| All six | 54,441 | 54,374 | 67 | 14,685 | 14,686 | 143 | 15 | 6 of 6 |

| Line | Needed | Found | Met |
| --- | --- | --- | --- |
| 1. Sharp words, all seeds | at most 137 of 54,846 lost | 67 lost | Yes |
| 1. Sharp words, one seed | at most one seed more than 45 of 9,141 down | none; the largest loss was 37 | Yes |
| 2. Sharp numbers | no net loss | one gained | Yes |
| 3. Blur | at most half the control's pages in five of six seeds | six of six | Yes |

A negative loss means the blur fit read more words than its control.

## Sharp arms, every model

Out of 9,141 ordinary words, 4,494 from held-out forms and 4,647 from
seen forms, 2,448 numeric words and 288 pages.

| Model | Ordinary words exact | Held-out forms | Seen forms | Numeric words exact | Complete pages | Pages with a numeric error | Words wrong only in letter case |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen `syllable-27` | 9,070 | 4,424 | 4,646 | 2,447 | 224 | 1 | 0 |
| `control-1217` | 9,070 | 4,424 | 4,646 | 2,447 | 224 | 1 | 0 |
| `blur-1217` | 9,077 | 4,434 | 4,643 | 2,447 | 234 | 2 | 9 |
| `control-1218` | 9,089 | 4,442 | 4,647 | 2,448 | 239 | 0 | 0 |
| `blur-1218` | 9,059 | 4,418 | 4,641 | 2,448 | 219 | 0 | 9 |
| `control-1219` | 9,056 | 4,413 | 4,643 | 2,448 | 209 | 0 | 7 |
| `blur-1219` | 9,060 | 4,422 | 4,638 | 2,448 | 217 | 0 | 15 |
| `control-1220` | 9,080 | 4,436 | 4,644 | 2,446 | 228 | 2 | 6 |
| `blur-1220` | 9,060 | 4,424 | 4,636 | 2,447 | 220 | 4 | 19 |
| `control-1221` | 9,079 | 4,432 | 4,647 | 2,448 | 232 | 0 | 3 |
| `blur-1221` | 9,042 | 4,415 | 4,627 | 2,448 | 202 | 6 | 8 |
| `control-1222` | 9,067 | 4,423 | 4,644 | 2,448 | 222 | 0 | 0 |
| `blur-1222` | 9,076 | 4,430 | 4,646 | 2,448 | 229 | 0 | 3 |

## `blur095`, every model

Out of 3,047 ordinary words, 1,498 held-out and 1,549 seen, 816
numeric words and 96 pages.

| Model | Ordinary words exact | Held-out forms | Seen forms | Numeric words exact | Complete pages | Pages with a numeric error | Words wrong only in letter case |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen `syllable-27` | 3,006 | 1,467 | 1,539 | 759 | 44 | 36 | 2 |
| `control-1217` | 3,006 | 1,467 | 1,539 | 759 | 44 | 36 | 2 |
| `blur-1217` | 3,025 | 1,476 | 1,549 | 814 | 75 | 2 | 5 |
| `control-1218` | 3,015 | 1,474 | 1,541 | 794 | 66 | 16 | 0 |
| `blur-1218` | 3,023 | 1,474 | 1,549 | 816 | 73 | 0 | 4 |
| `control-1219` | 3,001 | 1,467 | 1,534 | 758 | 42 | 36 | 3 |
| `blur-1219` | 3,023 | 1,476 | 1,547 | 811 | 72 | 6 | 5 |
| `control-1220` | 3,002 | 1,466 | 1,536 | 790 | 56 | 18 | 5 |
| `blur-1220` | 3,023 | 1,475 | 1,548 | 816 | 74 | 0 | 7 |
| `control-1221` | 2,996 | 1,466 | 1,530 | 782 | 56 | 23 | 2 |
| `blur-1221` | 3,020 | 1,473 | 1,547 | 812 | 69 | 6 | 3 |
| `control-1222` | 3,018 | 1,471 | 1,547 | 799 | 60 | 14 | 2 |
| `blur-1222` | 3,027 | 1,480 | 1,547 | 816 | 79 | 1 | 2 |

## Word forms read wrongly on the sharp arms

Out of 1,174 forms, 294 held-out and 880 seen.

| Model | Wrong at least once | of those held-out | of those seen | Wrong in more than half its occurrences | Wrong every time |
| --- | --- | --- | --- | --- | --- |
| Frozen `syllable-27` | 7 | 6 | 1 | 5 | 3 |
| `control-1217` | 7 | 6 | 1 | 5 | 3 |
| `blur-1217` | 10 | 8 | 2 | 5 | 5 |
| `control-1218` | 5 | 5 | 0 | 3 | 3 |
| `blur-1218` | 12 | 10 | 2 | 8 | 4 |
| `control-1219` | 7 | 6 | 1 | 6 | 4 |
| `blur-1219` | 14 | 10 | 4 | 8 | 4 |
| `control-1220` | 8 | 7 | 1 | 5 | 4 |
| `blur-1220` | 18 | 11 | 7 | 7 | 4 |
| `control-1221` | 6 | 6 | 0 | 4 | 3 |
| `blur-1221` | 20 | 11 | 9 | 9 | 8 |
| `control-1222` | 9 | 8 | 1 | 6 | 4 |
| `blur-1222` | 9 | 8 | 1 | 3 | 3 |

## Each blur fit against its control

Gained means the blur fit was right where its control was wrong.

| Seed | Arms | Ordinary words both read | gained | lost | Numeric words both read | gained | lost | Pages both left without a numeric error | cleared | given one | Pages both completed | gained | lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1217 | Sharp arms | 9,050 | 27 | 20 | 2,446 | 1 | 1 | 285 | 1 | 2 | 211 | 23 | 13 |
| 1217 | `blur095` | 3,002 | 23 | 4 | 759 | 55 | 0 | 60 | 34 | 0 | 44 | 31 | 0 |
| 1218 | Sharp arms | 9,058 | 1 | 31 | 2,448 | 0 | 0 | 288 | 0 | 0 | 218 | 1 | 21 |
| 1218 | `blur095` | 3,007 | 16 | 8 | 794 | 22 | 0 | 80 | 16 | 0 | 61 | 12 | 5 |
| 1219 | Sharp arms | 9,031 | 29 | 25 | 2,448 | 0 | 0 | 288 | 0 | 0 | 189 | 28 | 20 |
| 1219 | `blur095` | 2,993 | 30 | 8 | 758 | 53 | 0 | 59 | 31 | 1 | 38 | 34 | 4 |
| 1220 | Sharp arms | 9,045 | 15 | 35 | 2,445 | 2 | 1 | 282 | 2 | 4 | 203 | 17 | 25 |
| 1220 | `blur095` | 2,997 | 26 | 5 | 790 | 26 | 0 | 78 | 18 | 0 | 52 | 22 | 4 |
| 1221 | Sharp arms | 9,025 | 17 | 54 | 2,448 | 0 | 0 | 282 | 0 | 6 | 188 | 14 | 44 |
| 1221 | `blur095` | 2,986 | 34 | 10 | 782 | 30 | 0 | 71 | 19 | 2 | 50 | 19 | 6 |
| 1222 | Sharp arms | 9,058 | 18 | 9 | 2,448 | 0 | 0 | 288 | 0 | 0 | 213 | 16 | 9 |
| 1222 | `blur095` | 3,013 | 14 | 5 | 799 | 17 | 0 | 81 | 14 | 1 | 58 | 21 | 2 |

## Each fit against the frozen reader, sharp arms

| Fit | Ordinary words both read | gained | lost | Numeric words both read | gained | lost | Complete pages both | gained | lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `control-1217` | 9,070 | 0 | 0 | 2,447 | 0 | 0 | 224 | 0 | 0 |
| `blur-1217` | 9,050 | 27 | 20 | 2,446 | 1 | 1 | 211 | 23 | 13 |
| `control-1218` | 9,070 | 19 | 0 | 2,447 | 1 | 0 | 224 | 15 | 0 |
| `blur-1218` | 9,053 | 6 | 17 | 2,447 | 1 | 0 | 213 | 6 | 11 |
| `control-1219` | 9,053 | 3 | 17 | 2,447 | 1 | 0 | 207 | 2 | 17 |
| `blur-1219` | 9,043 | 17 | 27 | 2,447 | 1 | 0 | 201 | 16 | 23 |
| `control-1220` | 9,060 | 20 | 10 | 2,445 | 1 | 2 | 212 | 16 | 12 |
| `blur-1220` | 9,033 | 27 | 37 | 2,446 | 1 | 1 | 196 | 24 | 28 |
| `control-1221` | 9,065 | 14 | 5 | 2,447 | 1 | 0 | 219 | 13 | 5 |
| `blur-1221` | 9,019 | 23 | 51 | 2,447 | 1 | 0 | 183 | 19 | 41 |
| `control-1222` | 9,058 | 9 | 12 | 2,447 | 1 | 0 | 214 | 8 | 10 |
| `blur-1222` | 9,059 | 17 | 11 | 2,447 | 1 | 0 | 213 | 16 | 11 |

## Training

| Count | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- |
| Final development words exact of 4,736 | 4,708 | 4,701 | 4,704 | 4,689 | 4,704 | 4,697 |

| Count | Control 1220 | Blur 1220 | Control 1221 | Blur 1221 | Control 1222 | Blur 1222 |
| --- | --- | --- | --- | --- | --- | --- |
| Final development words exact of 4,736 | 4,710 | 4,706 | 4,698 | 4,708 | 4,706 | 4,694 |

The six new fits took 343 to 345 seconds each. The six older fits are
the Blur 111 weights, unchanged. Control seed 1217 again read every
crop as the frozen reader did.

The workstation that drives the lab restarted while the second new
fit was training. That fit ran to its end on the lab host and was
collected afterwards with its 20 epochs and matching digests. No fit
was started twice and no page had been read by then.

## What this shows

* **The sharp-page cost is small.** Over six seeds the blur fits lost
  174 ordinary words their controls read and gained 107 their controls
  missed, a net 67 of 54,846, or 0.12%. Three blur fits read more
  sharp words than their controls and three read fewer. The largest
  loss was 37 words of 9,141 in seed 1221.
* **Blur 111's failure was the panel.** That study's blur fits read 90
  and 85 fewer sharp words in seeds 1217 and 1219. The same two fits
  here read seven and four more than their controls. One word form
  that occurred 105 times made the difference there.
* **No sharp number was lost.** Every model read between 2,446 and
  2,448 of 2,448 sharp numeric words. The blur fits read one more in
  total.
* **The gain under blur repeated in new seeds.** At 0.95 pixel the
  three new controls had 18, 23 and 14 pages with a numeric error and
  their blur fits had none, six and one. Across all six seeds numeric
  words exact rose from between 758 and 799 of 816 with the controls
  to between 811 and 816 with the blur fits.
* **Blur fits also read more ordinary words under blur**, 3,020 to
  3,027 of 3,047 against 2,996 to 3,018 for the controls, and
  completed 69 to 79 of 96 blurred pages against 42 to 66.

## What the blur fits lose on sharp pages

These notes come from a private listing of words.

* The 174 words the blur fits lost were 33 distinct forms. 149 were
  Latin and 25 Bengali. 139 were in bold type. 124 came from held-out
  forms.
* 59 of the 174 were wrong only in letter case. In 54 of them the
  capital and small shapes of the letter match: a small `x` read as a
  capital 33 times in one word, and a capital `S` or `O` read as small
  21 times. The other five were `H`, `h` and `j`.
* The blur fits had 3 to 19 case-only errors each on the sharp arms
  and the controls none to seven.
* Each blur fit read 9 to 20 word forms wrongly at least once, each
  control five to nine. Forms wrong every time numbered three to
  eight for the blur fits and three or four for the controls.

## What this does not show

* That the blur recipe should replace the frozen reader. Meeting the
  three lines is a reason to test it on real scans. It was fitted and
  tested on pages from one generator in four type styles, with
  synthetic Gaussian blur.
* That its case errors are harmless. A reference that differs only in
  the case of `x`, `S` or `O` would be misread more often.
* Anything about noise, compression at lower quality, other
  typefaces, handwriting or mixed-script numbers. Half the word forms
  here are familiar to every fit and the rest share their style.
* Anything about confidence. Scores are not calibrated for the fits
  and content validation was not applied.

## Reproduction and private files

Keep the stages, fits, observations and scores owner-only outside
Git. Fit the new seeds with
[train_sharp113.py](../finetune/printed_words/train_sharp113.py) on
the Blur 111 stages and read with
[observe_sharp113.py](../finetune/printed_words/observe_sharp113.py) in
a network-disabled process on one reserved L40S. Stage, verify and
score the panel with `eval/sharp113.py` under Pillow 10.2.0. Each
model read 4,320 blind crops in 5.21 to 5.31 seconds.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/sharp113.py` | `0de44bbe086e5d3eb474a7d1004e8ab11d0136e01ec04bc581659490ef75a930` |
| Trainer wrapper | `aa8d51b740e51c0918ab2b7772058e79742aad70bf24e305a7ea001d206a406e` |
| Observer wrapper | `7de52dd3a3bb19ea6653633e51027a0b286fdc667f7e13a63cb228e8b14b09ca` |
| Panel lock | `b2052610eac83c536a8bab0491f55310440b3dacf3c69a8bcc7b9c070cc53f3d` |
| Blind crop manifest | `ab1416e96e82320d2c41868cafb66d5de45bd6faa76516cabbe154e5b138eb0b` |
| Model lock | `81e1228c2d0ada6a851321d8961a9c5e086c03b77a61fbb846d1f94837592bfe` |
| Weights, `control-1220` | `ec35eca992937034197b21b9fb0721e71322edbc4de9bb1f2d660f1b24d6b615` |
| Weights, `blur-1220` | `e65cdcf67ef65914d0ae52be6bc3464edc3d62f3307922a9b64cca38f28d3750` |
| Weights, `control-1221` | `fb1aba115426186b0453bc672f73f367a54a89a9737d5d3260e12aafcd1f4487` |
| Weights, `blur-1221` | `9542d2323a977ac6afa9dbf243f6d23464c43b30e098208e5fc64d82156af9c4` |
| Weights, `control-1222` | `dd2a7ce8e0166464b7c95726da520e95d3508cc025762edada300f262df6276a` |
| Weights, `blur-1222` | `26f9a81b1bac5db32ec5bbd24e13f1c9fcdb2c29107bd84e8d6e376a267ccbee` |
| Score | `52cc0b285850757ba35c3ffc1fba7daeb1534dcbb53049cfa275b1d42301f684` |

The weights of the six older fits are listed in the
[Blur 111 report](BLUR111.md#reproduction-and-private-files). The
thirteen observer summaries are in the private model and run records.

An independent reviewer checked both wrappers and the harness against
the protocol before any new fit and found no mismatch, leak or gap.
The wrapper checks ran in the training environment before the first
new fit. Every figure in the tables was checked by script against the
score file. After the reads an independent review of this report
found no wrong table figure or overclaim and judged the conclusion to
claim what the protocol allows and no more. It caught one range
attributed to the new seeds alone, which was corrected, and asked for
the column of pages both completed.

## Open questions for a separate request

* Does the blur recipe keep its gain, and its sharp reading, on real
  scans?
* Do more examples of same-shape capitals and small letters in
  training remove the case errors?
* Does a smaller share of blurred lines keep the gain with fewer case
  errors?
