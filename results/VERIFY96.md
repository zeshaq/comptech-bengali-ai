# A second number reader confirms more amounts but still accepts codes

**Keep the learned check offline.** In a matched synthetic comparison
the new pair correctly confirmed **8,556 of 9,216** Marks amount
readings (92.84%). Reader's existing Tight shape check confirmed
15. No wrong amount or digit reading matched the learned check in
either OCR family. However, both networks offered the same number on
**five of 768 alphanumeric code images**, from three sources. That
failed the [predeclared control requirement](../finetune/printed_words/VERIFY96.md).
Both OCR families disagreed with those five suggestions. A caller
with no other evidence must never treat an offer as a verified number.

## What improved

The paired increase was **92.676 percentage points**, with a 95%
interval of **91.558 to 93.739**. All 8,541 changes were gains.
Of 1,536 independent source groups, 1,481 gained at least one
confirmation and 55 tied. Each group produced six Marks comparisons
from three OCR seeds and two captures. We resampled whole groups
5,000 times. The 9,216 readings share sources, recognizers and
checks. A correct confirmation requires both correct text and the
original OCR box overlapping the target at IoU ≥ 0.50.

The gain came mainly from returning a usable second reading. Tight
returned only five full strings for 3,072 amount images and all five
were correct. It withheld 2,281 after segmentation, 769 for low
contrast and 17 for ambiguity. Pad returned two correct strings.
The learned pair supplied 2,941, of which 2,940 were correct. These
figures concern the invented 512 × 80 single-field rectangles. We kept OCR unchanged and made no automatic acceptance decisions.

Each row below covers 9,216 attempts. Correct OCR counts all correct
readings, including those without a second reading. Confirmed means
both readings are right and located. A recovery is a correct second
reading alongside an incorrect OCR read in the right place. A challenge
is a wrong second reading alongside correct OCR. No changes were made
to either stream. There were no misplaced agreements or disagreements
where neither answer was right.

| OCR and view | Check | Correct OCR | Comparable | Confirmed | Recoveries | Challenges | Inconclusive | Shared wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marks, amount | Tight | 8,884 | 15 | 15 | 0 | 0 | 9,201 | 0 |
| Marks, amount | Pad | 8,884 | 6 | 6 | 0 | 0 | 9,210 | 0 |
| Marks, amount | Learned | 8,884 | 8,823 | 8,556 | 264 | 3 | 393 | 0 |
| Marks, digits | Tight | 8,996 | 84 | 84 | 0 | 0 | 9,132 | 0 |
| Marks, digits | Pad | 8,996 | 30 | 30 | 0 | 0 | 9,186 | 0 |
| Marks, digits | Learned | 8,996 | 8,880 | 8,692 | 182 | 6 | 336 | 0 |
| Joint, amount | Tight | 9,033 | 15 | 15 | 0 | 0 | 9,201 | 0 |
| Joint, amount | Pad | 9,033 | 6 | 6 | 0 | 0 | 9,210 | 0 |
| Joint, amount | Learned | 9,033 | 8,823 | 8,673 | 147 | 3 | 393 | 0 |
| Joint, digits | Tight | 9,129 | 84 | 84 | 0 | 0 | 9,132 | 0 |
| Joint, digits | Pad | 9,129 | 30 | 30 | 0 | 0 | 9,186 | 0 |
| Joint, digits | Learned | 9,129 | 8,880 | 8,797 | 77 | 6 | 336 | 0 |

Marks made 332 amount errors. The second reader supplied the
correct alternative in 264 cases from 98 sources. The remaining
68 saw no offer. On three correct Marks readings, the second reader
instead repeated the same wrong alternative from one image. The
learned method correctly confirmed 4,392 of 4,608 originals and
4,164 of 4,608 JPEG captures. These totals exceed the required half
in each condition. The Joint figures are secondary.

## Where the models agreed

The two new networks saw every pixel, including the paper. They had
no candidate OCR text, boxes or prior scores. Both had to classify
the field as eligible and return the same nonempty string. An offer
on any control was a failure. The raw match count ignores eligibility
and excludes empty strings. We count ineligible cases first.
There were no eligible empty outputs. The amount and digit
figures below count images once before reusing a check across OCR runs.

| View | Images | Raw match | Ineligible | Disagree | Offers | Correct | Wrong | Outside scope |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount | 3,072 | 2,946 | 10 | 121 | 2,941 | 2,940 | 1 | 0 |
| Digits | 3,072 | 2,981 | 35 | 77 | 2,960 | 2,958 | 2 | 0 |
| Code | 768 | 127 | 761 | 2 | 5 | 0 | 0 | 5 |
| Two amounts | 256 | 36 | 256 | 0 | 0 | 0 | 0 | 0 |
| Bangla word | 384 | 0 | 384 | 0 | 0 | 0 | 0 | 0 |
| English word | 384 | 0 | 384 | 0 | 0 | 0 | 0 | 0 |
| Blank | 128 | 0 | 128 | 0 | 0 | 0 | 0 | 0 |

On codes, 122 of 127 raw agreements were withheld. Three original
images and two JPEG captures still received an offer. The two
eligibility heads passed 19 and 15 code images individually. The second
also passed one ordinary Bangla word. The agreement rule rejected it.

The checker pair itself made one wrong amount offer and two wrong
digit offers. OCR agreement happened to exclude these errors. The
models share a training distribution, code and architecture, so
the zero count of joint errors cannot establish safe independence.

| Checker and view | Images | Raw exact | Eligible | Eligible and exact |
| --- | ---: | ---: | ---: | ---: |
| 9601, amount | 3,072 | 2,991 | 3,072 | 2,991 |
| 9601, digits | 3,072 | 3,019 | 3,060 | 3,013 |
| 9602, amount | 3,072 | 3,009 | 3,062 | 3,002 |
| 9602, digits | 3,072 | 3,027 | 3,045 | 3,004 |

## Differences by capture, format and script

The first three columns count checker images. Each OCR column uses
three times the number of images. Format and script groups partition
the same captures in different ways. Bare retains the decimal point.
The digits view removes the amount marks while preserving digit
script and leading zeroes. Its format refers to the companion amount.

| View and group | Images | Offers | Correct offers | Marks confirmed | Marks recoveries | Joint confirmed | Joint recoveries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount, original | 1,536 | 1,473 | 1,472 | 4,392 | 24 | 4,402 | 14 |
| Amount, JPEG 65 | 1,536 | 1,468 | 1,468 | 4,164 | 240 | 4,271 | 133 |
| Amount, bare | 1,536 | 1,481 | 1,481 | 4,291 | 152 | 4,363 | 80 |
| Amount, grouped | 1,536 | 1,460 | 1,459 | 4,265 | 112 | 4,310 | 67 |
| Amount, Bengali | 768 | 763 | 763 | 2,177 | 112 | 2,215 | 74 |
| Amount, ASCII | 768 | 715 | 715 | 2,105 | 40 | 2,127 | 18 |
| Amount, block | 768 | 736 | 736 | 2,150 | 58 | 2,179 | 29 |
| Amount, alternating | 768 | 727 | 726 | 2,124 | 54 | 2,152 | 26 |
| Digits, original | 1,536 | 1,490 | 1,489 | 4,445 | 22 | 4,448 | 19 |
| Digits, JPEG 65 | 1,536 | 1,470 | 1,469 | 4,247 | 160 | 4,349 | 58 |
| Digits, bare | 1,536 | 1,479 | 1,477 | 4,333 | 98 | 4,380 | 51 |
| Digits, grouped | 1,536 | 1,481 | 1,481 | 4,359 | 84 | 4,417 | 26 |
| Digits, Bengali | 768 | 749 | 749 | 2,158 | 89 | 2,197 | 50 |
| Digits, ASCII | 768 | 730 | 728 | 2,164 | 20 | 2,184 | 0 |
| Digits, block | 768 | 739 | 739 | 2,192 | 25 | 2,202 | 15 |
| Digits, alternating | 768 | 742 | 742 | 2,178 | 48 | 2,214 | 12 |

### Separate OCR runs

Each seed reads 3,072 amounts and 3,072 digit companions.

| OCR | Amounts exact | Confirmed | Recoveries | Challenges | Digits exact | Confirmed | Recoveries | Challenges |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Marks 1217 | 2,958 | 2,850 | 90 | 1 | 2,999 | 2,897 | 61 | 2 |
| Marks 1218 | 2,962 | 2,851 | 89 | 1 | 3,007 | 2,902 | 56 | 2 |
| Marks 1219 | 2,964 | 2,855 | 85 | 1 | 2,990 | 2,893 | 65 | 2 |
| Joint 1217 | 3,010 | 2,891 | 49 | 1 | 3,044 | 2,933 | 25 | 2 |
| Joint 1218 | 3,013 | 2,891 | 49 | 1 | 3,042 | 2,931 | 27 | 2 |
| Joint 1219 | 3,010 | 2,891 | 49 | 1 | 3,043 | 2,933 | 25 | 2 |

### Agreement with three high OCR scores

All three OCR readings must reach 0.99 and match the same checker
offer. Each view has 3,072 captures, half originals and half JPEG.
This is a descriptive count. No score was recalibrated here.

| OCR and view | All agree | Original | JPEG 65 | All wrong |
| --- | ---: | ---: | ---: | ---: |
| Marks, amount | 2,644 | 1,414 | 1,230 | 0 |
| Marks, digits | 2,760 | 1,455 | 1,305 | 0 |
| Joint, amount | 2,728 | 1,431 | 1,297 | 0 |
| Joint, digits | 2,875 | 1,469 | 1,406 | 0 |

## Training, cost and audit

We trained two 115,921-parameter convolutional networks from scratch
on 30,720 invented images. Each took 9,600 updates over 20 epochs,
with no development selection. The primary and comparison OCR models
were frozen. See the [run instructions and exclusions](../finetune/printed_words/VERIFY96-RUN.md).
Eleven historical inventories depended on a different foreground
detector. Overlap with those lists remains unmeasured.

| Seed | Training seconds | Peak process MiB | Clipped steps | Final epoch CTC loss |
| --- | ---: | ---: | ---: | ---: |
| 9601 | 2,178.26 | 2,080.2 | 140 | 0.016411 |
| 9602 | 2,195.19 | 2,065.5 | 95 | 0.000345 |

Both networks together took 11.74 seconds in the recorded inference
loop on four CPU cores for 8,064 prepared images. The six OCR loops
took 41.25 to 45.77 seconds each. Reader recorded 17.28 seconds
of observation. These processes ran concurrently, on different
inputs to each stage, with different preparation costs. These timings
exclude service overhead.

Independent checks verified both fitted states and all 40 epoch
orders. Separate CPU inference reproduced all 8,064 ordered outputs
and 16,128 eligibility logits byte for byte. Another implementation
recomputed the image geometry and matched the 12,843 values in
the report, including the interval and the failed code check. The
seven checks below identify the private evidence without exposing
images, labels, model weights or individual predictions.

| Evidence | SHA-256 |
| --- | --- |
| Model lock | `f7b6009d1c9e340e4dbda97c0208273acfc3673df2e9aecb0e7c07d960848a7c` |
| Blind predictions | `91d481ffd890d7eef296c0f469fe0c3030f475425680d712830c0608c3b2315f` |
| Sealed reader evidence | `cd56b1f48b18ddaa1cf01a7ed7a5c316d0615f3b36c35be16ac6ee1d3eb5218a` |
| Outcome | `0af6aad70729f8e2e1bc23bd82bc73310ed214ad1cfff77b7fc89ee1d39a1c18` |
| Independent model verification | `c82e6e5293f534fad82a69d9702071247e3520e18dcbbf955185a003bae24c85` |
| Independent observation | `b27413893bcdb62a1d7846dc08c45aed73d55106bb8f8c0c7488e037d6b4c058` |
| Independent score replay | `4a03cb81ee312328b108c06f54993c25a2e78419593dd32b6f71b73ab66e67f4` |
