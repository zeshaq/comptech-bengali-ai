# Pages 107 · harder captures of the Pages 104 pages

**Keep the current models and routes.** Stronger JPEG compression, weak
contrast and pixel noise each left the reading of the 48
[Pages 104](PAGES104.md) pages almost unchanged, and every number
exact. Blur did the damage. A Gaussian blur of 1.2 pixels cut exact
words from 99.58% to 88.51%, left six complete pages and put a silent
numeric error on 35 of 48. The combined scan arm, with a lighter blur,
read 97.67% of words and kept 405 of 408 numbers.

The [protocol](PAGES107-PROTOCOL.md) fixed every level before any
capture was rendered. The panel was locked before the single read on
19 December 2026. Nothing was rerun.

## Result

| Arm | Lines found by Reader | Words exact and in position | Complete pages | Numeric words exact | Pages with a silent numeric error |
| --- | --- | --- | --- | --- | --- |
| `png`, the original | 540 of 540 | 1,881 of 1,889 (99.58%) | 41 of 48 | 408 of 408 | 0 of 48 |
| `jpeg48` | 540 of 540 | 1,880 of 1,889 (99.52%) | 40 of 48 | 408 of 408 | 0 of 48 |
| `contrast` | 540 of 540 | 1,881 of 1,889 (99.58%) | 41 of 48 | 408 of 408 | 0 of 48 |
| `noise` | 540 of 540 | 1,878 of 1,889 (99.42%) | 38 of 48 | 408 of 408 | 0 of 48 |
| `blur` | 540 of 540 | 1,672 of 1,889 (88.51%) | 6 of 48 | 335 of 408 | 35 of 48 |
| `scan` | 540 of 540 | 1,845 of 1,889 (97.67%) | 25 of 48 | 405 of 408 | 3 of 48 |

Resampling pages gives 95% intervals for words of 84.65–92.11% under
`blur` and 96.82–98.49% under `scan`, for complete pages of 4.17–22.92%
and 37.50–66.67%, and for silent pages of 60.42–85.42% and 0.00–14.58%.
No page was withheld at preparation or content validation. Referrals
are zero by construction. At the stage Reader covered every line in
every arm and split, merged or added none.

| Arm | Words lost and gained against the original | Lines lost and gained | Complete pages lost and gained | Digit sequences lost and gained | Words not located | Extra words emitted |
| --- | --- | --- | --- | --- | --- | --- |
| `jpeg48` | 1 and 0 | 1 and 0 | 1 and 0 | 0 and 0 | 0 | 0 |
| `contrast` | 0 and 0 | 0 and 0 | 0 and 0 | 0 and 0 | 0 | 0 |
| `noise` | 3 and 0 | 3 and 0 | 3 and 0 | 0 and 0 | 0 | 0 |
| `blur` | 211 and 2 | 155 and 2 | 36 and 1 | 34 and 0 | 16 | 48 |
| `scan` | 37 and 1 | 34 and 1 | 17 and 1 | 1 and 0 | 0 | 0 |

A digit sequence counts only the digits of a numeric word in order. A
comma read as a full stop loses the exact word and keeps the digit
sequence, which is why `blur` lost 73 exact numeric words and 34 digit
sequences.

| Arm | Words lost and gained, memo | Ledger | Form | Dense |
| --- | --- | --- | --- | --- |
| `jpeg48` | 0 and 0 | 0 and 0 | 0 and 0 | 1 and 0 |
| `contrast` | 0 and 0 | 0 and 0 | 0 and 0 | 0 and 0 |
| `noise` | 0 and 0 | 0 and 0 | 1 and 0 | 2 and 0 |
| `blur` | 25 and 1 | 23 and 1 | 31 and 0 | 132 and 0 |
| `scan` | 4 and 0 | 0 and 0 | 6 and 0 | 27 and 1 |

| Arm | Lexicon words exact of 288 | New words exact of 1,193 | Numeric words exact of 408 |
| --- | --- | --- | --- |
| `png` | 288 | 1,185 | 408 |
| `jpeg48` | 288 | 1,184 | 408 |
| `contrast` | 288 | 1,185 | 408 |
| `noise` | 288 | 1,182 | 408 |
| `blur` | 272 | 1,065 | 335 |
| `scan` | 288 | 1,152 | 405 |

| Layout | Words, `blur` | Complete pages, `blur` | Silent numeric words, `blur` | Words, `scan` | Complete pages, `scan` | Silent numeric words, `scan` |
| --- | --- | --- | --- | --- | --- | --- |
| Memo | 360 of 388 | 2 of 12 | 13 of 96 | 380 of 388 | 6 of 12 | 0 of 96 |
| Ledger | 339 of 362 | 3 of 12 | 17 of 120 | 361 of 362 | 11 of 12 | 0 of 120 |
| Form | 399 of 430 | 1 of 12 | 19 of 96 | 424 of 430 | 7 of 12 | 1 of 96 |
| Dense | 574 of 709 | 0 of 12 | 24 of 96 | 680 of 709 | 1 of 12 | 2 of 96 |

| Arm | Pixels changed from the original, of 62.9 million | Mean absolute difference in grey levels | Pages with the same line bands as the original |
| --- | --- | --- | --- |
| `jpeg48` | 2.8 million | 0.49 | 17 of 48 |
| `contrast` | 62.9 million | 32.14 | 35 of 48 |
| `noise` | 31.5 million | 6.26 | 26 of 48 |
| `blur` | 4.2 million | 2.93 | 1 of 48 |
| `scan` | 62.9 million | 33.02 | 6 of 48 |

| Cause of a silent numeric error | `blur` | `scan` |
| --- | --- | --- |
| Decimal mark changed | 45 | 2 |
| Digit sequence changed | 34 | 1 |
| Number split | 20 | 0 |
| Number not located | 16 | 0 |
| Zero gained or lost | 3 | 0 |
| Digit read as a letter | 1 | 0 |
| Sign or mark changed | 0 | 1 |
| Extra numeric words emitted | 46 | 0 |

One word can have more than one cause. The other four arms had none.

**The control repeated.** Every count of the `png` arm equals the
Pages 104 original, on identical crops.

## What went wrong

* **Blur and numbers.** 73 numeric words carried a silent error under
  `blur`. A comma was read as a full stop 42 times, which changes a
  thousands separator into a decimal point. Bengali ৩ was read as ০
  13 times. 16 numeric words were not located and the reader emitted
  46 extra numeric words, mostly pieces of split numbers.
* **Blur and words.** Bangla vowel signs and conjunct parts dropped
  out, and Latin `j`, `i`, `l` and `t` were exchanged. Words in serif
  regular were exact 358 times of 479, against 455 of 472 in sans
  regular. Words set at 26 to 29 pixels were exact 744 times of 901,
  against 823 of 880 at 30 to 33 pixels.
* **Scan.** The three numeric errors were two commas read as full
  stops and one hyphen read as a digit. Most word errors were the sans
  `j` confusion from Pages 104 and exchanged Bangla letters. The dense
  layout, with the smallest type, kept one complete page of twelve.
* **Scores.** Under `blur`, 91 of the 201 located wrong words had a raw
  word score of at least 0.95. Content validation accepted all 288 page
  observations.

## What this does and does not show

* At this level Reader's contrast stretch undid the loss of contrast,
  as the protocol expected. Compression at quality 48 and noise of 24
  grey levels cost at most three words and no number.
* At these levels blur was the only fault that mattered. It changed
  few pixels, and by little, and did by far the most harm. Pixel
  difference from the original did not predict the damage.
* The danger under blur is silent. Reader found every line, every page
  validated, and a comma still became a decimal point.
* One level per degradation. Nothing here locates the blur at which
  reading starts to fail, or says how sharp real scans are.
* Synthetic degradations of clean renderings, easy single-script
  numbers, one read. The harder tokens of [Pages 105](PAGES105.md)
  were not combined with these captures.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 3,240 blind crops in 4.10 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages107.py` and `test_pages107.py`.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages107.py` | `ba6fcaf4b74b089a594e52501462addd2c76f11fe25ecb993111f85c4019c222` |
| Stage lock | `ae848d86dddac38fec3b50f28899bf5a505d200605185beb5a4b6ede95153adc` |
| Blind crop manifest | `6ed26e6b785967a634c71c7d7dc8cc0f9bbd12719a729e0cdcf49c199f700c52` |
| Observer summary | `6ef668ff12e3249c18a981b31b0a484d723413055fb85cff5aa9d63995d3f9bd` |
| Raw score | `518e10cccb3b4815607577063116e3e027286bf5b8a7d62474e021f9f4a04b04` |
| Score with content validation | `faa01508c93643dac72f2e9477bbeeccf9ab0fd80d304961a109c08a973f1ceb` |

Content validation changed no count. An independent reviewer checked
the harness before the lock and found no wrong number, leak or protocol
mismatch. The tests it found too loose were tightened before staging
without changing the harness. Every figure in the result tables was
checked by script against the score files. After the read an
independent review of this report found no wrong number. It asked for
the paired line, page and layout counts and the cause table, which
were added, and for three sentences to be narrowed, which is done.
The notes under "What went wrong" come from a private per-word
listing.

## Open questions for a separate request

* At what blur does reading start to fail, by type size and typeface?
* Does a sharpness measure on the line crop predict the failure well
  enough to refer a blurred page before it is read?
* Do the harder tokens of Pages 105 fail more often under blur?
