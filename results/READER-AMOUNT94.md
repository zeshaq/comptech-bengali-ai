# What can an independent shape reading confirm?

**The independent reader returned a token on nine of 3,072 amount
images.** All nine were clean, bare decimals which all twelve OCR
fits already read correctly. It returned no amount on any JPEG and
no token on a field that OCR got wrong. Keep the original readings
and leave uncertain cases unresolved. This experiment provides no
evidence that the check can protect against a plausible numeric error.

The [previous receipt replay](READER-FIELDS92.md) had no wrong
observed total. We therefore compared two separate reading methods
on the [printed field study](AMOUNTS86.md), which does contain wrong
whole amounts. Neither result measures a complete extraction pipeline.

## Primary diagnostic

The [predeclared comparison](../eval/READER-AMOUNT94.md) used
the three Marks fits on every amount source and both captures.
Tight used the original OCR rectangle. Pad added up to two source
pixels on each side within the caller's image. The OCR rectangle
remained the basis for placement under both views. A shared wrong
literal would occur if two nonempty tokens agreed with each other
and disagreed with the reference, including a misplaced agreement.
A possible recovery requires correct original placement, a wrong
nonempty OCR string and a correct whole shape token. No text was
repaired or replaced.

* In **9,216** Marks attempts, Tight made **27** agreements and
  **9,189** comparisons were inconclusive. Zero of the 27 agreements
  had a wrong literal. This represents nine distinct images read
  by three models each. The 306 OCR errors were all inconclusive,
  including the one image on which three high scores agreed on the
  same wrong amount.
* Pad yielded 12 joint hits, losing 15 and gaining none. That is
  **−0.163 percentage points** with a paired 95% interval of
  **−0.326 to −0.033**. Shared wrong strings and possible recoveries
  remained zero. Their resampled differences were identically zero.
  The resampling kept all three seeds and both captures of each
  of 1,536 sources together across 5,000 draws with PCG64 seed 9401.
* Every one of the 12 individual fits had the same pattern of
  comparisons. For amounts each had nine joint exact readings with
  Tight and four with Pad, out of 3,072. On digit strings each had
  20 and 11 respectively out of 3,072. All remaining comparisons
  were inconclusive. No shared wrong reading, misplaced agreement,
  wrong challenge, other disagreement or possible recovery occurred
  in any arm or seed. There were no distinct sources with a shared
  mistake, including at 0.99 or under three-way agreement.

The test reveals **very low coverage**. Zero shared mistakes on so
few agreements cannot establish reliability. A refusal is neither
a successful verification nor evidence of a wrong OCR result.

## What Reader returned, once per image

| Input and view | Images | Read | Low contrast | Segmentation | Ambiguous | Geometry | No region |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount tight | 3,072 | 9 | 768 | 2,277 | 18 | 0 | 0 |
| Amount pad | 3,072 | 4 | 768 | 2,289 | 11 | 0 | 0 |
| Digits tight | 3,072 | 20 | 769 | 2,255 | 28 | 0 | 0 |
| Digits pad | 3,072 | 11 | 769 | 2,280 | 12 | 0 | 0 |
| Code tight | 768 | 0 | 193 | 571 | 4 | 0 | 0 |
| Code pad | 768 | 0 | 193 | 573 | 2 | 0 | 0 |
| Bangla tight | 384 | 0 | 96 | 284 | 3 | 1 | 0 |
| Bangla pad | 384 | 0 | 96 | 285 | 2 | 1 | 0 |
| English tight | 384 | 0 | 96 | 283 | 5 | 0 | 0 |
| English pad | 384 | 0 | 96 | 284 | 4 | 0 | 0 |
| Pair tight | 256 | 0 | 64 | 192 | 0 | 0 | 0 |
| Pair pad | 256 | 0 | 64 | 192 | 0 | 0 | 0 |
| Blank tight | 128 | 0 | 0 | 0 | 0 | 0 | 128 |
| Blank pad | 128 | 0 | 0 | 0 | 0 | 0 | 128 |

All returned tokens were literally correct and located. All controls
were withheld. There were no oversize or unavailable outcomes. Reader
requires compatible connected components at multiple intensity
thresholds and screens faint marks. Its segmentation category includes
several causes. The categories above are the original responses.
The routine has no taka symbol in its alphabet. A marked amount with
that prefix cannot be an exact match, even if all digits are correct.
No symbol was stripped to increase the match rate.

| Factor | Images per type | Amount tight | Amount pad | Digits tight | Digits pad |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 1,536 | 9 | 4 | 20 | 11 |
| JPEG 65 | 1,536 | 0 | 0 | 0 | 0 |
| Bare | 1,536 | 9 | 4 | 9 | 5 |
| Grouped | 1,536 | 0 | 0 | 11 | 6 |
| ASCII | 768 | 6 | 3 | 9 | 2 |
| Bengali | 768 | 2 | 1 | 7 | 7 |
| Alternating | 768 | 0 | 0 | 2 | 1 |
| Block | 768 | 1 | 0 | 2 | 1 |

Clean and JPEG rows form one partition. Bare and grouped form another.
For digit-only images the format is that of the paired amount.
Block switches once between digit scripts. The final four rows form
the script partition. The 1,536 amount JPEGs all returned segmentation
under each crop. Of the 1,536 digit JPEGs, 1,535 returned segmentation
and one returned low contrast in each view.

## Integrity and runtime

The [blind observer](../eval/reader_amount94.py) at `349219f` used
only the verified grayscale images and pinned font files with the
two Reader modules from `704f61294ba2170a9d6bcdff672d9d7be24a6640`.
It passed raw pixels and dimensions to the amount search. No text
proposal, role, amount length, language model or correction entered
the shape reading. The separate [scorer](../eval/reader_amount94_study.py)
at `dcadea9` authenticated the two observation sets and all twelve
OCR runs before joining anonymous IDs to references. It checked the
7,936 occupied regions across all runs and all 128 missing regions.

The four-worker CPU observation took 17.09 seconds, 17.69 seconds
including setup, verification and serialization before writing.
The workstation used Python 3.12.3, Pillow 10.2.0, FreeType 2.13.2
and NumPy 2.5.5. A separate implementation matched 792 shape counts,
13,920 comparison counts, 576 unanimity counts and 24 secondary
results. These are scripted component measurements. No service
request or caller-visible action occurred.

| Receipt | SHA-256 |
| --- | --- |
| Study 86 result | `7496881784b1cb1a23022dd21f8e0421656b6346d04ee09c62362c64efec6d22` |
| Reader observations | `9f8afc72214988358649e234af3d512d4ef344f9df71b74a72109e5f16542c0b` |
| Analysis | `b3429df223d7deabafd235813be0b5a7d37d699ac695e886c11de7714527c2df` |
| Score | `54a3fcef0be35d65964317641b437f35483bb35b76fc1350cb4e22527976c21d` |
| Independent replay | `ebc2277b8d235178e699baecd386b9bc06882c1872272c945348b775087fad54` |
