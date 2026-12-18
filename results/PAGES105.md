# Pages 105 · harder numeric tokens on the Pages 104 layouts

**Keep the current models and routes.** With a change of digit script
inside a token or letters inside a code, the frozen scratch reader read
355 of 408 numeric words exactly from the original and 358 from the
JPEG copy. Three of every four pages carried a numeric error that
nothing flagged. The unchanged control tokens and the ordinary words on
the same pages read exactly as in [Pages 104](PAGES104.md), so the loss
belongs to the tokens and not to the layouts.

The [protocol](PAGES105-PROTOCOL.md) was written and the panel locked
before the single read on 19 December 2026. Nothing was rerun.

## Result

| Count | Lossless original | JPEG, quality 78 |
| --- | --- | --- |
| Lines found by Reader | 540 of 540 | 540 of 540 |
| Words exact and in position | 1,828 of 1,889 (96.77%) | 1,830 of 1,889 (96.88%) |
| Complete pages | 11 of 48 (22.92%) | 12 of 48 (25.00%) |
| Numeric words exact | 355 of 408 | 358 of 408 |
| Pages with a silent numeric error | 36 of 48 (75.00%) | 35 of 48 (72.92%) |
| Numeric words with a silent error | 53 of 408 | 50 of 408 |
| Referrals | 0 by construction | 0 by construction |
| Pages withheld at preparation or content validation | 0 | 0 |

Resampling pages gives 95% intervals of 95.97–97.49% and 96.13–97.59%
for words, 12.50–35.42% and 12.50–37.50% for complete pages, and
62.50–85.42% and 60.42–85.42% for silent pages. Every reference word
was located. No token was split, merged, missed or invented in either
arm. Every error is a located word with the wrong text.

| Token label | Words | Exact, original | Exact, JPEG | Only the digit script changed | Other wrong text |
| --- | --- | --- | --- | --- | --- |
| `single`, unchanged control | 161 | 161 | 161 | 0 and 0 | 0 and 0 |
| `switch_in_run` | 103 | 71 | 72 | 22 and 22 | 10 and 9 |
| `switch_at_mark` | 48 | 42 | 43 | 2 and 1 | 4 and 4 |
| `one_letter` | 48 | 40 | 40 | 0 and 0 | 8 and 8 |
| `letters` | 48 | 41 | 42 | 0 and 0 | 7 and 6 |

| Layout | Words, original | Words, JPEG | Complete pages, original | Complete pages, JPEG | Silent numeric words, original | Silent numeric words, JPEG |
| --- | --- | --- | --- | --- | --- | --- |
| Memo | 373 of 388 | 373 of 388 | 2 of 12 | 2 of 12 | 11 of 96 | 11 of 96 |
| Ledger | 349 of 362 | 350 of 362 | 3 of 12 | 4 of 12 | 12 of 120 | 11 of 120 |
| Form | 413 of 430 | 414 of 430 | 3 of 12 | 3 of 12 | 17 of 96 | 15 of 96 |
| Dense | 693 of 709 | 693 of 709 | 3 of 12 | 3 of 12 | 13 of 96 | 13 of 96 |

| Cause of a silent numeric error | Original | JPEG |
| --- | --- | --- |
| Digit script changed | 38 | 36 |
| of which the digit values were kept | 24 | 23 |
| Digit sequence changed | 20 | 18 |
| Letter changed to another character | 8 | 8 |
| Digit read as a letter | 3 | 3 |
| Letter read as a digit | 3 | 2 |
| Sign or mark changed | 2 | 2 |

One word can have more than one cause.

**Against Pages 104 on the same pages.** All 161 control tokens were
exact in both arms. Ordinary words were exact 1,473 and 1,472 times of
1,481, the same counts as before. A harder token did not disturb its
neighbours.

**JPEG against the original.** The copy gained three numeric words,
one each in `switch_in_run`, `switch_at_mark` and `letters`, and lost
none. It lost the same ordinary word as in Pages 104. The two arms are
not meaningfully different.

## What went wrong

* **Script switches.** All 74 wrong readings of a switched token across
  both arms come from two pairs of lookalike digits. In 47 words only a
  zero changed script, between Bengali ০ and ASCII 0, which keeps the
  value and loses the spelling. In the other 27 an ASCII 8 and a Bengali
  ৪ were exchanged, which changes the value. No other digit was misread
  in any switched token. The same digits were always correct in the
  single-script controls. Across both arms the sans face read 61 of 100
  `switch_in_run` words exactly and the serif face 82 of 106.
* **Letters.** Of 25 misread letters across both arms, 12 lost their
  case, four became a hyphen, four became another lower-case letter and
  five became a zero. In six words a zero was read as a capital O.
* **Scores.** Of the 103 wrong numeric readings across both arms, 36
  had a raw word score of at least 0.95 and 19 of at least 0.99. At the
  same time 82 of the 713 correct numeric readings scored below 0.95.
  Content validation accepted all 96 page observations.

## What this does and does not show

* The earlier failures on [mixed-script numbers](PRINTED-NUMERALS.md)
  and [letters in codes](LETTER100.md) persist on whole pages in new
  layouts. They are a property of the token and the reader.
* A page that looks complete and well placed can still carry a changed
  identifier. Position evidence does not protect the value.
* The script-switch errors are confined to digits whose shapes
  coincide across the two scripts. A reader can use the neighbouring
  digits to choose the script only when a token keeps to one script.
  Whether switched spellings occur in real documents is a product
  question.
* Clean renderings, capital letters from a list without digit
  lookalikes, one switch per token, one read. The rates do not predict
  real pages. The harness produces no caller-visible notice, so
  referrals say nothing about review volume.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 1,080 blind crops in 1.40 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages105.py` and `test_pages105.py`.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages105.py` | `3a6c3cce2255245ff2be957d8a8608266e703605d20e77edf795230b1a62a9e1` |
| Stage lock | `d9074cfd3c2110c1866e0cf758f0aa24e142f5e8a464979e156228fa5ad98eb9` |
| Blind crop manifest | `e999b4dc8dab58119ca2d5fb5804ef71a2e6addcf88454dbe79d836e0459a6a6` |
| Observer summary | `aa39f07041d457a016786c3d159acf56c7974e740275e05bf5c82a8ac6837f22` |
| Raw score | `3248ed9ba435e1927d641ecbb22ed70600c3c1edf080447f64d6b737d5bef3c6` |
| Score with content validation | `647717e223ec22c0042ddb6b23560c7ef76d91eda037f02dce12e08d447ba8b3` |

The raw section of the second score file is identical to the first, and
content validation changed no count. Every figure in the result tables
was checked by script against the score files. The notes under
"What went wrong" come from a private per-word listing. No reviewer
was available before the lock. After the read, one independent review
of the harness found no wrong number or protocol mismatch, and one of
this report found no wrong number, overclaim or inconsistency in the
figures it could reach. It could not reach the per-label table, which
rests on the script check.

## Open questions for a separate request

* Would a rule that refers every numeric reading with two digit
  scripts, or with a zero, 8 or ৪ beside a letter or a script change,
  catch these errors, and how many correct words would it refer?
* Do real documents contain a script switch inside one number? Reader
  and its callers should decide whether to preserve, refer or reject it.
* Does the sans `j` confusion from Pages 104 persist on other words?
