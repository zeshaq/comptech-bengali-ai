# Real 118 protocol · why do real scans fail, and does a pretrained reader do better?

Written on 20 December 2026 before PaddleOCR read any of these crops and
before any error was sorted. This is a development diagnostic on pages
already used for development. It cannot qualify a model and is not the
proposed [pilot test](../docs/ACCEPTANCE.md).

## Questions

[Real 114](REAL114.md) found that the frozen `syllable-27` reads 60.65% of
words on real scanned books against 99.5% on clean generated pages.

1. Which kinds of failure account for the unread words?
2. On the same line crops, do PaddleOCR v1 or its printed base read more
   words than `syllable-27`?

## Data, fixed

The six development books of Real 114, 137 pages. Its set-aside rule
keeps 91 pages, 2,459 line crops. The frozen reader's stored reading is
reused. **The 39 test books are not opened.** Already known from a quick
development score: the frozen reader read 50.9% of all development words,
from 14.6% to 82.7% by book.

## Part 1 · sorting every unread word

Tokens and matching are Real 114's scorer, unchanged. Each reference word
or number the scorer calls unread gets the first class that fits. The
transcript line's band is the crop, within eight places of its
proportional position on the page, whose reading is most similar to the
line. Similarity is the share of characters in common, spaces removed.

| Order | Class | Rule |
| --- | --- | --- |
| 1 | Line lost | The best similarity is below 0.30. The line was not cut out, or nothing usable was read. |
| 2 | Writing form | The word is in the band once digit script, joiners and the two encodings of ড়, ঢ় and য় are ignored. |
| 3 | Spacing | The word is in the band's text once all spaces are removed. |
| 4 | One sign wrong | A token in the band is one insertion, deletion or substitution away, for words of three or more code points. |
| 5 | Badly misread | Anything else. |

The classes describe the reading, not the cause. To separate typeface,
print or scan quality, cropping and transcript faults, 60 unread words are
drawn at random with seed 118, ten from each book, from classes 4 and 5.
Their line crops are inspected by eye beside the transcript line and the
reading, and each is given one main cause. That is one observer's
judgement on a small sample, and the report must say so.

## Part 2 · the same crops, two pretrained readers

PaddleOCR v1 and its printed base each read the 2,459 crops once with the
V1 Lines 112 call: one crop per call, prompt `OCR:`, greedy decoding, at
most 256 new tokens, seed 42, offline job runner, no network. Both are
lab only. Their licence bars them from Gateway.

A pretrained reader is called **clearly better** when, against
`syllable-27` over the 91 pages, it

* reads at least five percentage points more words,
* reads no fewer numbers, with Bengali and ASCII digits kept distinct, and
* reads more words in at least four of the six books.

Word positions are not scored. PaddleOCR returns none.

## What the result decides

| Finding | Next step to propose |
| --- | --- |
| A pretrained reader is clearly better | Stop extending the small reader for real scans. Look for a pretrained model with a usable licence. |
| Neither is, and line loss is the largest class | Page preparation first. |
| Neither is, and classes 4 and 5 dominate | Training material first, led by the main cause in the inspected sample. |

One read per model. No prompt, crop, class or line changes afterwards.
