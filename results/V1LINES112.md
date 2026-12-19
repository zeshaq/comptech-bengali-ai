# V1 Lines 112 · PaddleOCR v1 on line crops the scratch reader has read

**Do not build word evidence for PaddleOCR v1 for printed pages. It
met neither line fixed in advance.** On the sharp arms it read 95.23%
of words and 82.52% of numeric words, against lines of 98% and 99%. On
the knee arms it had 122 pages with a numeric error where the frozen
scratch reader had 52, out of 144. Its text hardly changed with blur.
On the sharp original it missed 73 numbers, and for 46 of them it
wrote the right number in ASCII digits where the page had Bengali
digits.

The [protocol](V1LINES112-PROTOCOL.md) fixed the crops, the call, the
text-only scoring and both lines before the read. v1 read the 5,400
blind crops of the locked [Blur 111](BLUR111.md) panel once on 19
December 2026 under the owner's lab-only exception. Nothing was rerun.

## Result against the two lines fixed in advance

| Line | v1 | Needed | Met |
| --- | --- | --- | --- |
| 1. Printed reader: words read on sharp arms | 5,551 of 5,829 (95.23%) | 98% | No |
| 1. Printed reader: numeric words read on sharp arms | 1,010 of 1,224 (82.52%) | 99% | No |
| 2. Second look: knee pages with a numeric error | 122, scratch reader 52 | at most 26 | No |

## Both readers, text only

Each arm has 540 lines, 1,943 words, 408 numeric words and 48 pages.
The scratch reader's figures here ignore word positions.

| Arm | Lines exact, v1 | scratch | Words read, v1 | scratch | Numeric words read, v1 | scratch | Pages with a numeric error, v1 | scratch | Exact pages, v1 | scratch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 456 | 533 | 1,848 | 1,936 | 335 | 408 | 38 | 0 | 9 | 43 |
| `blur065` | 457 | 528 | 1,851 | 1,931 | 335 | 408 | 40 | 0 | 7 | 37 |
| `blur075` | 455 | 524 | 1,849 | 1,927 | 334 | 407 | 40 | 1 | 8 | 33 |
| `blur085` | 456 | 518 | 1,850 | 1,921 | 333 | 400 | 40 | 7 | 8 | 31 |
| `blur095` | 452 | 498 | 1,846 | 1,897 | 330 | 383 | 42 | 17 | 6 | 23 |
| `blur105` | 449 | 457 | 1,843 | 1,850 | 328 | 365 | 40 | 28 | 8 | 13 |
| `blur125` | 432 | 352 | 1,821 | 1,655 | 319 | 316 | 41 | 35 | 5 | 7 |
| `jpeg48` | 453 | 531 | 1,848 | 1,934 | 333 | 408 | 40 | 0 | 7 | 41 |
| `noise` | 461 | 530 | 1,855 | 1,933 | 342 | 408 | 37 | 0 | 9 | 39 |
| `scan08` | 442 | 496 | 1,828 | 1,896 | 323 | 401 | 41 | 7 | 5 | 25 |
| Knee arms together | 1,357 | 1,473 | 5,539 | 5,668 | 991 | 1,148 | 122 | 52 | 22 | 67 |
| Sharp arms together | 1,370 | 1,594 | 5,551 | 5,803 | 1,010 | 1,224 | 115 | 0 | 25 | 123 |

| Arm | Extra words, v1 | scratch | Empty lines, v1 | scratch |
| --- | --- | --- | --- | --- |
| `png`, the original | 97 | 7 | 0 | 0 |
| `blur065` | 96 | 12 | 0 | 0 |
| `blur075` | 98 | 16 | 0 | 0 |
| `blur085` | 96 | 22 | 0 | 0 |
| `blur095` | 98 | 48 | 0 | 0 |
| `blur105` | 101 | 99 | 0 | 0 |
| `blur125` | 119 | 323 | 0 | 0 |
| `jpeg48` | 98 | 9 | 0 | 0 |
| `noise` | 91 | 10 | 0 | 0 |
| `scan08` | 362 | 47 | 0 | 0 |
| Knee arms together | 295 | 169 | 0 | 0 |
| Sharp arms together | 286 | 26 | 0 | 0 |

## v1 against the scratch reader on the same crops

Gained means v1 was right where the scratch reader was wrong.

| Arm | Lines both exact | v1 gained | v1 lost | Numeric words both read | v1 gained | v1 lost | Pages both left without a numeric error | v1 cleared | v1 gave one |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `png`, the original | 451 | 5 | 82 | 335 | 0 | 73 | 10 | 0 | 38 |
| `blur065` | 449 | 8 | 79 | 335 | 0 | 73 | 8 | 0 | 40 |
| `blur075` | 443 | 12 | 81 | 333 | 1 | 74 | 8 | 0 | 39 |
| `blur085` | 438 | 18 | 80 | 326 | 7 | 74 | 8 | 0 | 33 |
| `blur095` | 420 | 32 | 78 | 310 | 20 | 73 | 4 | 2 | 27 |
| `blur105` | 388 | 61 | 69 | 297 | 31 | 68 | 3 | 5 | 17 |
| `blur125` | 301 | 131 | 51 | 259 | 60 | 57 | 1 | 6 | 12 |
| `jpeg48` | 446 | 7 | 85 | 333 | 0 | 75 | 8 | 0 | 40 |
| `noise` | 455 | 6 | 75 | 342 | 0 | 66 | 11 | 0 | 37 |
| `scan08` | 410 | 32 | 86 | 319 | 4 | 82 | 6 | 1 | 35 |
| Knee arms together | 1,246 | 111 | 227 | 933 | 58 | 215 | 15 | 7 | 77 |
| Sharp arms together | 1,352 | 18 | 242 | 1,010 | 0 | 214 | 29 | 0 | 115 |

## What this shows

* **v1 is not a printed reader for these pages.** On the sharp
  original it missed 73 of 408 numeric words and left 38 of 48 pages
  with a numeric error. The scratch reader missed none.
* **v1 is not a second look either.** On the knee arms it read 58
  numbers the scratch reader got wrong and missed 215 the scratch
  reader got right. It cleared seven pages of a numeric error and gave
  one to 77.
* **Its text barely moves with blur.** From the original to a
  1.25-pixel blur v1 went from 1,848 to 1,821 words and from 456 to 432
  exact lines. The scratch reader went from 1,936 to 1,655 and from 533
  to 352. At 1.25 pixels v1 read more words and more lines than the
  scratch reader, and three more numbers.
* **It invents words under noise.** v1 added 362 extra words in
  `scan08` and 91 to 119 in each other arm. One reading ran to the
  256-token limit, repeating single letters in the private listing.
  No reading was empty.

## What v1 got wrong on the sharp original

These notes come from a private listing.

* Of the 73 numeric words v1 missed, 71 were written in Bengali digits
  and two in ASCII digits.
* For 46 of them the reading held the same number with every Bengali
  digit replaced by its ASCII digit. The [decision log](../docs/DECISIONS.md)
  counts that as a changed spelling and not as exact.
* It missed 22 ordinary words, 15 Bengali and seven Latin.
* The misses were spread evenly over the four type styles, 16 to 20
  each.

## What this does not show

* How v1 reads whole pages, handwriting or real scans. It read
  full-width printed line crops about 50 pixels high, from the
  generator family the scratch reader was trained on.
* That another prompt or an instruction to keep digit scripts would
  not help. One prompt, `OCR:`, was tried.
* Anything about placing v1's words on the page. The scoring is text
  only.
* That digit script would matter to a caller who wants a value and not
  a spelling. Counted by value, 46 of the 73 misses on the sharp
  original would be right, and v1 would still miss 27 of its 408
  numbers.
* Anything beyond this one panel of synthetic captures with easy
  single-script numbers.

## Reproduction and private files

Keep the run and scores owner-only outside Git. v1 ran once through
the [offline job runner](../docs/OFFLINE-JOBS.md) with
`ocr --model v1 --batch-size 1` on one reserved L40S with no network.
It read 5,400 crops in 737 seconds, 7.3 a second, with 1,854 MiB
reserved. The runner's receipt verified the code and output hashes.
This was the runner's first GPU job. Score with `eval/v1lines112.py`.

| Item | SHA-256 |
| --- | --- |
| Scorer `eval/v1lines112.py` | `bd7144f4050ba473ed2a9102f38ebcc05fb4d5b1de579861c6cbbcfe4892b41b` |
| Benchmark script `scripts/bench_ocr.py` | `dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7` |
| Panel lock | `9c8576731a8f50dafb7737560677a360af42de6e8625640d561a0592ddc91dff` |
| Blind crop manifest | `4d3ded4b5d8a3b02920af71e0520eddbd96279564df3c6bf13d103ab36ab8fa0` |
| v1 summary | `03dd58b5d86eb523e4317237e90c0ebf298a78ad4b4557621eade7fb97777427` |
| v1 predictions | `1678787d18b4e5214fc6905dc7e8398894d3ec763e935d2158db435a02c4b38c` |
| Scratch reader summary | `3e8ead00548f29249f60c70792db0b37a7957521d39f070090d2add76edb38d7` |
| Score | `7c291de581465855699f9e8161d5d0e8e43ca7d1a5f35e32db9c5760283496aa` |

An independent reviewer checked the scorer against the protocol
before the read and found no mismatch or leak. The three test gaps it
named were closed before the read. Every figure in the tables was
checked by script against the score file. After the read an
independent review of this report found no wrong number or overclaim.
The limit it found missing was added.

## Open questions for a separate request

* Does v1 keep Bengali digits when the whole line is Bengali, or when
  the prompt asks for the original script?
* Is its steadiness under blur useful as a check on the scratch
  reader's words, apart from numbers?
