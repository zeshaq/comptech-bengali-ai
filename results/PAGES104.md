# Pages 104 · printed pages on unfamiliar layouts

**Keep the current models and routes.** On 48 invented pages in four
new one-column layouts, the frozen scratch reader placed and read about
99.5% of words correctly from both the lossless original and a JPEG
copy. Every numeric word was exact. Only 41 and 40 of the 48 pages were
completely correct. This is a development baseline on clean rasters.
It cannot qualify a model.

The [protocol](PAGES104-PROTOCOL.md) was written and the panel locked
before the single read on 19 December 2026. Nothing was rerun.

## Result

| Count | Lossless original | JPEG, quality 78 |
| --- | --- | --- |
| Lines found by Reader | 540 of 540 | 540 of 540 |
| Words exact and in position | 1,881 of 1,889 (99.58%) | 1,880 of 1,889 (99.52%) |
| Complete pages | 41 of 48 (85.42%) | 40 of 48 (83.33%) |
| Numeric words exact | 408 of 408 | 408 of 408 |
| Pages with a silent numeric error | 0 of 48 | 0 of 48 |
| Numeric words with a silent error | 0 of 408 | 0 of 408 |
| Referrals | 0 by construction | 0 by construction |
| Pages withheld at preparation or content validation | 0 | 0 |

Resampling pages gives 95% intervals of 99.26–99.84% and 99.20–99.80%
for words, and 75.00–93.75% and 72.92–93.75% for complete pages. No
word was missed and no extra word was emitted in either arm. Every
error is a located word with the wrong text.

| Layout | Words, original | Words, JPEG | Complete pages, original | Complete pages, JPEG |
| --- | --- | --- | --- | --- |
| Memo | 384 of 388 | 384 of 388 | 9 of 12 | 9 of 12 |
| Ledger | 361 of 362 | 361 of 362 | 11 of 12 | 11 of 12 |
| Form | 430 of 430 | 429 of 430 | 12 of 12 | 11 of 12 |
| Dense | 706 of 709 | 706 of 709 | 9 of 12 | 9 of 12 |

| Reference words | Original | JPEG |
| --- | --- | --- |
| In the reader's original word lists | 288 of 288 | 288 of 288 |
| New word forms | 1,185 of 1,193 | 1,184 of 1,193 |
| Numeric | 408 of 408 | 408 of 408 |

**JPEG against the original.** The copy lost one word, and with it one
line and one complete page, on a form page. It gained nothing. No
digit outcome changed. The copy altered
2.7 million of 62.9 million pixels. Reader placed the same line bands
on 25 of the 48 copies and found every line on all of them.

## What went wrong

All 17 misreadings across the two arms come from two word forms, both
new to the reader.

* A Latin word containing `j` was read with `i` in the sans face: 7 of
  12 occurrences in the original and 8 of 12 in the copy. All 12 serif
  occurrences were correct in both arms.
* A Bangla word with a reph conjunct was misread once in serif bold in
  each arm, on the same page. Its other 21 occurrences were correct.

The raw word scores of the 17 wrong readings ranged from 0.49 to 1.00.
Nine were at least 0.95. Content validation accepted all 96 page
observations. Nothing in this path would have flagged these words.

## What this does and does not show

* Layout alone did not break line finding, word placement or numbers
  here. Wide gaps before right-aligned amounts, two-column label rows,
  centred headings and tight row pitch were all read in order.
* Zero silent numeric errors on 48 pages still allows a true page rate
  of up to about 6%. The resampling interval is degenerate at zero.
* Complete pages stay well below the proposed 95%. Two word forms
  account for every incomplete page.
* The pages are clean renderings in typefaces the reader has seen.
  Each numeric token used one digit script and no letters. Earlier
  failures on [mixed-script numbers](PRINTED-NUMERALS.md),
  [letters in codes](LETTER100.md) and [stronger compression](CAPTURES83.md)
  were not exercised. One read, one JPEG setting, no rotation or noise.
* The offline harness produces no caller-visible notice. Referrals are
  therefore zero by definition and say nothing about review volume.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 1,080 blind crops in 1.39 seconds.

```sh
umask 077
S=eval/pages104.py
python3 -B -m unittest discover -s eval -p test_pages104.py
python3 -B "$S" stage "$NEW_STAGE" --reader "$READER"
python3 -B "$S" verify "$STAGE" --reader "$READER" --lock-sha "$LOCK"
python3 -B "$S" raw "$STAGE" --reader "$READER" --lock-sha "$LOCK" \
  --run "$RUN" --summary-sha "$SUMMARY"
python3 -B eval/printed_confidence.py apply "$STAGE/inputs" "$RUN" "$MODEL" \
  "$ESTIMATOR_SHA" "$CALIBRATION" --inputs-sha "$INPUTS_SHA"
python3 -B "$S" score "$STAGE" --reader "$READER" --lock-sha "$LOCK" \
  --run "$RUN" --summary-sha "$SUMMARY" --model "$MODEL" --calibration "$CALIBRATION"
```

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages104.py` | `71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f` |
| Stage lock | `57b31a5b399fa867f2e97fea59edc6a1609e68566a791509dbcd9316854ec398` |
| Blind crop manifest | `9ed0086612804a92fcdedcedba116ef3a5a318edf0bfb7aff56ba85d7bb1754f` |
| Observer summary | `d1ee4b214d3ad1e6853ab687944854014d19e5be288428873a1d78c71f429384` |
| Raw score | `5dfa773ec7d694f19651e7749ee474c149ebe4e82ecc285c4f14620bea9f0c5f` |
| Score with content validation | `debb843914447c952ec2df7959f2eb9347c31359afc0af12e3b19dd2f4c425e3` |

The raw section of the second score file is identical to the first.
An independent reviewer checked the harness before the lock. After the
read a second independent review compared this report with the score
file and found no wrong number, overclaim or inconsistency. It could
not reach the pixel and line-band figures, which were checked by script
with every other figure.

## Open questions for a separate request

* Does the sans `j` confusion persist on other words and sizes?
* Do these layouts stay exact with mixed-script tokens, letters in
  codes, lower JPEG quality or scanned captures?
