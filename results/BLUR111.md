# Blur 111 · training the printed reader on blurred lines

**Keep the frozen reader. The blur recipe removed most numeric errors
under blur in all three seeds, and it failed two of the three lines
fixed in advance.** Across the three knee arms, pages with a numeric
error fell from 52, 22 and 52 with the control fits to 9, 2 and 3 with
the blur fits, out of 144. Two blur fits then read 90 and 85 fewer
words on sharp pages than their controls, against a limit of six. The
third was 15 development words below its control, against a limit of
ten. Most of the sharp-page movement was one Bengali word form that
the six fits read correctly anywhere from 4 to 105 times out of 105,
and the three control fits alone from 17 to 105.

The [protocol](BLUR111-PROTOCOL.md) fixed the recipe, the six fits, the
test panel and the three lines before the first fit. The panel was
locked before training, and the six fits were listed in a model lock
before any page was read. Each of the seven models read the same
5,400 blind crops once on 19 December 2026. Nothing was refitted or
rerun. No fit is released or proposed to Reader.

Columns below read: the frozen `syllable-27`, then the control and
blur fit for each seed.

## Result against the three lines fixed in advance

| Seed | Knee pages with a numeric error, control | blur | Line 1 met | Sharp words exact, control | blur | Sharp numeric words exact, control | blur | Line 2 met | Development words exact, control | blur | Line 3 met |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1217 | 52 | 9 | Yes | 5,803 | 5,713 | 1,224 | 1,224 | No | 4,708 | 4,701 | Yes |
| 1218 | 22 | 2 | Yes | 5,741 | 5,751 | 1,224 | 1,224 | Yes | 4,704 | 4,689 | No |
| 1219 | 52 | 3 | Yes | 5,793 | 5,708 | 1,224 | 1,224 | No | 4,704 | 4,697 | Yes |

Line 1 asks for at most half the control's count. Line 2 allows six
fewer sharp words and no fewer numeric words. Line 3 allows ten fewer
development words. The recipe needed every line in every seed. It met
line 1 three times, line 2 once and line 3 twice.

## Pages with a numeric error, out of 48

| Arm | Frozen | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `blur065` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `blur075` | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| `blur085` | 7 | 7 | 2 | 3 | 0 | 8 | 0 |
| `blur095` | 17 | 17 | 3 | 6 | 1 | 16 | 1 |
| `blur105` | 28 | 28 | 4 | 13 | 1 | 28 | 2 |
| `blur125` | 35 | 35 | 9 | 31 | 6 | 35 | 12 |
| `jpeg48` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `noise` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `scan08` | 7 | 7 | 0 | 5 | 3 | 10 | 0 |
| Knee arms together | 52 | 52 | 9 | 22 | 2 | 52 | 3 |
| Sharp arms together | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Numeric words exact, out of 408 for an arm

| Arm | Frozen | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 408 | 408 | 408 | 408 | 408 | 408 | 408 |
| `blur065` | 408 | 408 | 408 | 408 | 408 | 408 | 408 |
| `blur075` | 407 | 407 | 408 | 408 | 408 | 408 | 408 |
| `blur085` | 400 | 400 | 405 | 404 | 408 | 398 | 408 |
| `blur095` | 383 | 383 | 404 | 397 | 407 | 385 | 407 |
| `blur105` | 365 | 365 | 403 | 383 | 407 | 364 | 404 |
| `blur125` | 316 | 316 | 395 | 335 | 400 | 302 | 392 |
| `jpeg48` | 408 | 408 | 408 | 408 | 408 | 408 | 408 |
| `noise` | 408 | 408 | 408 | 408 | 408 | 408 | 408 |
| `scan08` | 401 | 401 | 408 | 406 | 407 | 398 | 408 |
| Knee arms together | 1148 | 1148 | 1212 | 1184 | 1222 | 1147 | 1219 |
| Sharp arms together | 1224 | 1224 | 1224 | 1224 | 1224 | 1224 | 1224 |

## Words exact and in position, out of 1,943 for an arm

| Arm | Frozen | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 1,936 | 1,936 | 1,903 | 1,916 | 1,916 | 1,931 | 1,905 |
| `blur065` | 1,931 | 1,931 | 1,907 | 1,909 | 1,920 | 1,931 | 1,904 |
| `blur075` | 1,927 | 1,927 | 1,907 | 1,909 | 1,922 | 1,931 | 1,903 |
| `blur085` | 1,921 | 1,921 | 1,901 | 1,905 | 1,920 | 1,917 | 1,902 |
| `blur095` | 1,897 | 1,897 | 1,900 | 1,892 | 1,913 | 1,900 | 1,901 |
| `blur105` | 1,850 | 1,850 | 1,899 | 1,858 | 1,910 | 1,861 | 1,896 |
| `blur125` | 1,655 | 1,655 | 1,886 | 1,680 | 1,896 | 1,640 | 1,883 |
| `jpeg48` | 1,934 | 1,934 | 1,906 | 1,911 | 1,919 | 1,933 | 1,901 |
| `noise` | 1,933 | 1,933 | 1,904 | 1,914 | 1,916 | 1,929 | 1,902 |
| `scan08` | 1,896 | 1,896 | 1,897 | 1,867 | 1,904 | 1,900 | 1,898 |
| Knee arms together | 5,668 | 5,668 | 5,700 | 5,655 | 5,743 | 5,678 | 5,699 |
| Sharp arms together | 5,803 | 5,803 | 5,713 | 5,741 | 5,751 | 5,793 | 5,708 |

## Complete pages, out of 48 for an arm

| Arm | Frozen | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 43 | 43 | 24 | 30 | 30 | 38 | 25 |
| `blur065` | 37 | 37 | 24 | 25 | 30 | 38 | 26 |
| `blur075` | 33 | 33 | 24 | 24 | 31 | 38 | 26 |
| `blur085` | 31 | 31 | 21 | 24 | 29 | 31 | 26 |
| `blur095` | 23 | 23 | 20 | 22 | 26 | 25 | 25 |
| `blur105` | 13 | 13 | 20 | 19 | 28 | 12 | 26 |
| `blur125` | 7 | 7 | 18 | 7 | 24 | 7 | 22 |
| `jpeg48` | 41 | 41 | 23 | 26 | 31 | 38 | 23 |
| `noise` | 39 | 39 | 23 | 28 | 30 | 37 | 22 |
| `scan08` | 25 | 25 | 20 | 17 | 25 | 27 | 23 |
| Knee arms together | 67 | 67 | 61 | 65 | 83 | 68 | 77 |
| Sharp arms together | 123 | 123 | 70 | 84 | 91 | 113 | 70 |

## Each blur fit against its control

Gained means the blur fit was right where its control was wrong.
"Pages cleared of a numeric error" counts pages, the other pairs count
words or complete pages.

| Seed | Arms | Words gained | Words lost | Numeric words gained | Numeric words lost | Pages cleared of a numeric error | Pages given one | Complete pages gained | Complete pages lost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1217 | Knee arms | 135 | 103 | 72 | 8 | 45 | 2 | 26 | 32 |
| 1217 | Sharp arms | 16 | 106 | 0 | 0 | 0 | 0 | 6 | 59 |
| 1217 | `blur065` | 10 | 34 | 0 | 0 | 0 | 0 | 3 | 16 |
| 1217 | `blur075` | 11 | 31 | 1 | 0 | 1 | 0 | 4 | 13 |
| 1217 | `blur125` | 251 | 20 | 81 | 2 | 26 | 0 | 14 | 3 |
| 1217 | `scan08` | 24 | 23 | 7 | 0 | 7 | 0 | 4 | 9 |
| 1218 | Knee arms | 103 | 15 | 38 | 0 | 20 | 0 | 20 | 2 |
| 1218 | Sharp arms | 31 | 21 | 0 | 0 | 0 | 0 | 13 | 6 |
| 1218 | `blur065` | 17 | 6 | 0 | 0 | 0 | 0 | 7 | 2 |
| 1218 | `blur075` | 16 | 3 | 0 | 0 | 0 | 0 | 7 | 0 |
| 1218 | `blur125` | 226 | 10 | 65 | 0 | 25 | 0 | 17 | 0 |
| 1218 | `scan08` | 49 | 12 | 2 | 1 | 5 | 3 | 10 | 2 |
| 1219 | Knee arms | 125 | 104 | 72 | 0 | 49 | 0 | 34 | 25 |
| 1219 | Sharp arms | 27 | 112 | 0 | 0 | 0 | 0 | 13 | 56 |
| 1219 | `blur065` | 10 | 37 | 0 | 0 | 0 | 0 | 5 | 17 |
| 1219 | `blur075` | 10 | 38 | 0 | 0 | 0 | 0 | 5 | 17 |
| 1219 | `blur125` | 264 | 21 | 90 | 0 | 23 | 0 | 16 | 1 |
| 1219 | `scan08` | 36 | 38 | 10 | 0 | 10 | 0 | 7 | 11 |

What both fits of a seed got right:

| Seed | Arms | Words both read | Numeric words both read | Pages both left without a numeric error | Pages both completed |
| --- | --- | --- | --- | --- | --- |
| 1217 | Knee arms | 5,565 | 1,140 | 90 | 35 |
| 1217 | Sharp arms | 5,697 | 1,224 | 144 | 64 |
| 1218 | Knee arms | 5,640 | 1,184 | 122 | 63 |
| 1218 | Sharp arms | 5,720 | 1,224 | 144 | 78 |
| 1219 | Knee arms | 5,574 | 1,147 | 92 | 43 |
| 1219 | Sharp arms | 5,681 | 1,224 | 144 | 57 |

## Each fit against the frozen reader

| Fit | Arms | Words gained | Words lost | Numeric words gained | Numeric words lost | Pages cleared of a numeric error | Pages given one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `control-1217` | Knee arms | 0 | 0 | 0 | 0 | 0 | 0 |
| `control-1217` | Sharp arms | 0 | 0 | 0 | 0 | 0 | 0 |
| `blur-1217` | Knee arms | 135 | 103 | 72 | 8 | 45 | 2 |
| `blur-1217` | Sharp arms | 16 | 106 | 0 | 0 | 0 | 0 |
| `control-1218` | Knee arms | 87 | 100 | 37 | 1 | 30 | 0 |
| `control-1218` | Sharp arms | 18 | 80 | 0 | 0 | 0 | 0 |
| `blur-1218` | Knee arms | 142 | 67 | 74 | 0 | 50 | 0 |
| `blur-1218` | Sharp arms | 8 | 60 | 0 | 0 | 0 | 0 |
| `control-1219` | Knee arms | 44 | 34 | 7 | 8 | 3 | 3 |
| `control-1219` | Sharp arms | 11 | 21 | 0 | 0 | 0 | 0 |
| `blur-1219` | Knee arms | 127 | 96 | 71 | 0 | 49 | 0 |
| `blur-1219` | Sharp arms | 13 | 108 | 0 | 0 | 0 | 0 |

## Numeric errors on the knee arms, by kind

One wrong number can fall under more than one kind.

| Model | Wrong numeric words | Changed comma or full stop | Changed digits | Split | Merged | Missing | Lost a zero | Gained a zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `syllable-27` | 76 | 54 | 24 | 7 | 0 | 4 | 0 | 6 |
| `control-1217` | 76 | 54 | 24 | 7 | 0 | 4 | 0 | 6 |
| `blur-1217` | 12 | 2 | 10 | 4 | 6 | 6 | 0 | 0 |
| `control-1218` | 40 | 33 | 8 | 7 | 0 | 5 | 0 | 0 |
| `blur-1218` | 2 | 0 | 2 | 2 | 0 | 1 | 0 | 0 |
| `control-1219` | 77 | 53 | 25 | 9 | 0 | 4 | 0 | 7 |
| `blur-1219` | 5 | 2 | 3 | 3 | 0 | 2 | 0 | 0 |

## Knee pages with a numeric error, by type style, out of 36

| Model | Sans regular | Sans bold | Serif regular | Serif bold |
| --- | --- | --- | --- | --- |
| `syllable-27` | 0 | 14 | 28 | 10 |
| `control-1217` | 0 | 14 | 28 | 10 |
| `blur-1217` | 0 | 3 | 6 | 0 |
| `control-1218` | 0 | 1 | 20 | 1 |
| `blur-1218` | 0 | 0 | 2 | 0 |
| `control-1219` | 0 | 14 | 28 | 10 |
| `blur-1219` | 0 | 0 | 3 | 0 |

## Training

| Count | Control 1217 | Blur 1217 | Control 1218 | Blur 1218 | Control 1219 | Blur 1219 |
| --- | --- | --- | --- | --- | --- | --- |
| Final development words exact of 4,736 | 4,708 | 4,701 | 4,704 | 4,689 | 4,704 | 4,697 |

Each fit took 339 to 345 seconds. Control seed 1217 reproduced the
frozen reader: its tensor bytes are identical and it read every crop
the same way. The harness's own check compares file digests and says
no, because the weights file embeds the digest of a configuration
that carries a timestamp. The tensor comparison was run outside the
harness after that was seen.

## What this shows

* **Blur in training moved the knee.** In every seed the blur fit had
  far fewer knee pages with a numeric error than its control, and
  gained 72, 38 and 72 numeric words while losing 8, none and none.
  The comma read as a full stop, 54, 33 and 53 times with the
  controls, happened 2, 0 and 2 times with the blur fits.
* **It also helped beyond the trained range, against the stated
  expectation.** The protocol expected no gain at 1.25 pixels, because
  the reader's word preparation cuts off a comma's tail there. Pages
  with a numeric error at 1.25 pixels fell from 35, 31 and 35 to 9, 6
  and 12. That expectation was wrong.
* **It helped in the scan arm in two seeds.** Pages with a numeric
  error went from 7 to 0 and from 10 to 0, and from 5 to 3 in seed
  1218, with no noise or compression in training.
* **No sharp number was lost.** All 1,224 numeric words on the sharp
  arms were exact for every model.
* **The seed alone moves both measures.** Control seed 1218 had 22
  knee pages with a numeric error where the other two controls had
  52, and read 62 fewer sharp words than control seed 1217. The three
  lines compare each blur fit with its own control, and one of those
  controls was already unlike the others.

## What went wrong on sharp pages

These notes come from a private listing of words. The panel uses 58
ordinary word forms, each many times, so one form can move a count by
a hundred.

* **One Bengali word.** A word with a reph conjunct occurs 105 times
  on the sharp arms. The frozen reader read it correctly 95 times,
  control seeds 1218 and 1219 read it 17 and 105 times, and the blur
  fits 4, 42 and 25 times. It accounts for 91 of the 106 sharp words
  that blur seed 1217 lost and 80 of the 112 that blur seed 1219 lost.
  It also accounts for all 80 sharp words that control seed 1218 lost
  against the frozen reader.
* **One English word.** `Subject`, with a sans `j` that
  [Pages 104](PAGES104.md) also found fragile, occurs 45 times. The
  controls read it 29, 45 and 11 times and the blur fits 41, 30 and 36.
* **Capitals read as lower case.** Blur seeds 1217 and 1219 read an
  initial capital `S` or `O` as lower case 11 and 32 times across five
  words. The blur fit of seed 1218 and the three controls never did.
  Outside the two unstable forms above, this is the whole sharp loss.
* **Complete pages follow those words.** Sharp complete pages fell
  from 123 and 113 to 70 and 70 in seeds 1217 and 1219, and rose from
  84 to 91 in seed 1218.

## What this does not show

* That a blur-trained reader is safe on sharp pages. Two of three
  seeds failed the sharp line, and the capital-letter change appeared
  only in blur fits.
* That it is unsafe either. This panel cannot measure sharp reading to
  within six words when one word form swings by a hundred between
  seeds of the unchanged recipe. The line was set too tight for the
  panel, and that was not known before the read.
* Anything about real scans, other typefaces or handwriting. The test
  pages come from the generator family that made the training lines.
  Synthetic Gaussian blur in training and test, three seeds, easy
  single-script numbers, one read per model.
* Anything about confidence. Scores are not calibrated for the new
  fits and content validation was not applied.

## Reproduction and private files

Keep the stages, fits, observations and scores owner-only outside
Git. Build the training stages with
[blur111_stage.py](../finetune/printed_words/blur111_stage.py), fit
with [train_blur111.py](../finetune/printed_words/train_blur111.py)
and read with
[observe_blur111.py](../finetune/printed_words/observe_blur111.py) in
a network-disabled process on one reserved L40S. Stage, verify and
score the panel with `eval/blur111.py`. The stage builder ran with
Pillow 13.0.0 and the panel with Pillow 10.2.0, and each rebuilds byte
for byte only under the release that built it. Each model read 5,400
blind crops in 6.63 to 6.71 seconds.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/blur111.py` | `4e97a68c1e8cdceb5411fb76e0952a73436c5a8d7eb9de842b2ae86b373ad69c` |
| Stage builder | `ef5b19c048b0f09c7eff1dc8a4a397094320c8ad9c9cb9a6103ff3278dcea9f0` |
| Trainer wrapper | `3f569bc6b32c7bcc262a15abb09bd640609a59226ba56532f2e3c2ec1ca84c34` |
| Observer wrapper | `597adf1043ef9a51ab7dd8af0c8ac588c7f7cd3e9b1ea6833bb3f2a2810067ce` |
| Panel lock | `9c8576731a8f50dafb7737560677a360af42de6e8625640d561a0592ddc91dff` |
| Blind crop manifest | `4d3ded4b5d8a3b02920af71e0520eddbd96279564df3c6bf13d103ab36ab8fa0` |
| Model lock | `ff668d357804f8f277df14ce817e7a0a5f2bcd5580dbb4c0b4ed1265d7027928` |
| Weights, `control-1217` | `8efc526000088ff6c834fc4fb8a3e64ca1cf18fb188fe804b37eb2194195fdea` |
| Weights, `blur-1217` | `81b36fc700323f5e0ab17c907513a0011d9ced5db9bba6382aedda57d34d743d` |
| Weights, `control-1218` | `b7d7d0022718e6dfd0827a10faaca93208a6c2de8d32ad5bb351d60c62707f47` |
| Weights, `blur-1218` | `de89ce700e1fc9a212d1d2249ce762c17ed15a5c600c8f3f545e3cf3a5d97299` |
| Weights, `control-1219` | `7b17e729d8cd3e808d33e3be7a9e56ca77f96ffaf2a8cf0b2e16715851ea53b9` |
| Weights, `blur-1219` | `7c7211aab94f80739cbcb2434b00cc470149a71372ed7c5a6ca78069f0364bf7` |
| Observer summary, `syllable-27` | `3e8ead00548f29249f60c70792db0b37a7957521d39f070090d2add76edb38d7` |
| Observer summary, `control-1217` | `99b7210c96966b9a0ddd2d8fa3a1f5c652a58fc2104caf98b2370119526f7da7` |
| Observer summary, `blur-1217` | `06c3f1298a366a5f164633b8fd42d2a69e224af5281a976c50b7c26941172045` |
| Observer summary, `control-1218` | `ac3de593267902856f69181379a1c3f59981ebf5f9f9e614289339863c70511b` |
| Observer summary, `blur-1218` | `fca214b72d80e83b57fc3ec16aef34a2187dc2171bf648d0ae2c5508c3f515bf` |
| Observer summary, `control-1219` | `887618e7784951ae33b817b17c40af695bfaec2762d2779e2ec4570521279f3c` |
| Observer summary, `blur-1219` | `04717371957babe46d04c9c8df3f9425c0f1e9d2377b7673987675690fc6fa00` |
| Score | `306ae17b5ee5e04c1f66dc75ca60cac07dc0e5558201ac5350489e90f4d556f9` |

An independent reviewer checked the builder, both wrappers and the
harness against the protocol before any fit and found no mismatch or
leak. The reproduction check it asked for was added before staging.
The wrapper checks ran in the training environment before the first
fit. Every figure in the tables was checked by script against the
score file. After the reads an independent review of this report
found no wrong number or overclaim and judged the conclusion to
follow the protocol's rule. The table of what both fits read was
added at its request and one sentence was made exact.

## Open questions for a separate request

* Does the sharp-page cost survive a panel with hundreds of word
  forms and more seeds, or is it the two unstable forms?
* Does a smaller share of blurred lines keep the knee gain with fewer
  capitals read as lower case?
* Why does the unchanged recipe read one reph conjunct 17 times with
  one seed and 105 times with another, and would more examples of it
  in training settle it for every fit?
* Does the gain hold on real scans?
