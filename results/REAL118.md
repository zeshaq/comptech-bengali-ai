# Real 118 · a pretrained reader reads real scans clearly better

**On real scanned books the printed PaddleOCR base is clearly better than
our small reader.** Over 91 development pages it read 18,898 of 20,206
words (93.53%) against 15,606 (77.23%) for the frozen `syllable-27`, and
253 of 298 numbers against 214. It met all three conditions fixed in
advance. PaddleOCR v1, our handwriting fine-tune of that base, read
90.79% of words but 51 fewer numbers than `syllable-27`, so it did not.

The [protocol](REAL118-PROTOCOL.md) said what this means: stop extending
the small reader for real scans and look for a pretrained model with a
usable licence. The base itself is not that model. Its licence is CC
BY-SA 4.0, which the [Gateway policy](../docs/MODEL-OPERATIONS.md) does
not accept, and it returns no word positions. Nothing is released and no
route changes.

This is development evidence on six books already used for development.
The 39 test books were not opened.

## Three readers, the same 2,459 line crops

| Reader | Words read | Numbers read | Characters matched | Extra words | Extra numbers | Pages with every number right and none added |
| --- | --- | --- | --- | --- | --- | --- |
| `syllable-27` | 15,606 of 20,206 (77.23%) | 214 of 298 | 92,934 of 103,501 | 4,255 | 314 | 18 of 91 |
| PaddleOCR v1 | 18,345 of 20,206 (90.79%) | 163 of 298 | 97,720 of 103,501 | 2,519 | 132 | 17 of 91 |
| PaddleOCR base | 18,898 of 20,206 (93.53%) | 253 of 298 | 98,754 of 103,501 | 1,288 | 20 | 47 of 91 |

| Condition fixed in advance | Needed | v1 | Base |
| --- | --- | --- | --- |
| More words, percentage points | at least 5 | +13.56 | +16.29 |
| Numbers against `syllable-27` | no fewer | −51 | +39 |
| Books with more words | at least 4 of 6 | 6 | 6 |
| Clearly better | all three | No | Yes |

| Book | `syllable-27` words | v1 words | Base words | Base numbers |
| --- | --- | --- | --- | --- |
| 1 | 3,976 of 4,574 | 4,150 | 4,337 | 5 of 23 |
| 2 | 2,800 of 3,215 | 3,107 | 3,160 | 8 of 19 |
| 3 | 991 of 1,604 | 1,485 | 1,547 | 33 of 40 |
| 4 | 388 of 1,317 | 652 | 685 | 0 of 4 |
| 5 | 3,845 of 5,334 | 4,981 | 5,121 | 155 of 160 |
| 6 | 3,606 of 4,162 | 3,970 | 4,048 | 52 of 52 |

Book 4 is the lowest book for every reader. The two pretrained readers
reach about half of its words and `syllable-27` under a third. Its scans
hold two columns that the segmenter joins into one line, which a better
reader alone cannot repair.

A check added after the result, outside the fixed lines: with Bengali and
ASCII digits treated as equal, v1 read 240 numbers and `syllable-27` 215.
Most of v1's lost numbers have the right value in the other script.

## Why the small reader misses words

| Class of unread word or number | Count |
| --- | --- |
| Badly misread | 1,854 |
| One sign wrong | 924 |
| Line lost | 803 |
| Spacing | 757 |
| Writing form | 346 |
| **All** | **4,684** |

Of the 803 in lost lines, 555 are in book 4.

Sixty words from the first two classes, ten from each book, were inspected
by eye. This is one observer's judgement on a small sample.

| Main cause | Words |
| --- | --- |
| Clear print in a typeface the reader does not know | 35 |
| Crop holds another column, neighbouring lines or a picture | 13 |
| Faint, broken or over-heavy print | 6 |
| Transcript mistake or a different mark | 4 |
| Matched to the wrong crop | 2 |

Typeface is the main cause seen, and bad crops the second. Poor print was
uncommon and blur was not the pattern.

## Limits

* The base model's training data is not documented here. It may have seen
  these books or ones like them, which would flatter it. Pages we know are
  unseen are needed before its accuracy is quoted.
* On generated pages the order was the reverse for v1
  ([V1 Lines 112](V1LINES112.md)). Those pages use the fonts
  `syllable-27` was trained on.
* The set-aside rule removed 46 of 137 pages, so all figures describe
  pages the segmenter handled acceptably.
* Only 298 numbers were scored, and 45 were still wrong with the base.
* The word classes depend on matching each transcript line to a crop.

## Reproduction

Crops, readings and scores stay outside Git. Each PaddleOCR model read
the crops once at batch one on one L40S, in 669 seconds for v1 and 625
for the base, with no empty answers and one v1 answer cut at 256 tokens.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/real118.py` | `11b3691f263e9b7e0d76d513a17c7f8c731daeed0eea347ad51254f7ccfe18d7` |
| Protocol | `78adb8b36cf7535c786a4796c70da4e7d288d8879ffd4e3cff2ef9a9aa380a08` |
| Crop manifest | `f4c5d3137977ffd5dbfbc5ac4ea944f9672746f2a5dbbf4764935b4b903a2319` |
| Private score | `6f22d60c5792785be3e0a70a8b4dfeba039f22a50f1d5322ce1dfd0ad6cce8a2` |
