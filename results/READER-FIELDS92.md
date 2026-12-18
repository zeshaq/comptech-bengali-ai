# What reached the three receipt fields?

**Reader marked 219 of 252 present fields as observed. All 219
had the correct source words, spelling and normalized value.** It
made no false observation in 36 absent slots. It left 29 correctly
read dates ambiguous and rejected the four incorrect totals as
invalid. The optional amount check raised 31 additional issues on
correct totals. There was no incorrect observed amount here on
which to measure its ability to catch mistakes.

These are the [same 96 synthetic receipts](READER-RECEIPT-PAGES.md)
with the same 48 paired edits and known rotations. The extractor
received all four label spellings per role. It saw no reference
values, hints about required fields or expected locations. The
[audit plan](../eval/READER-FIELDS92.md) was fixed before replay.
The outcome describes a template-aware local extraction check.
It provides no evidence of end-to-end safety on unseen documents.

## Evidence by role

| Field | Present | Correct raw value in place | Correctly observed | With a linked issue after enabling amount checks |
| --- | ---: | ---: | ---: | ---: |
| Receipt identifier | 84 | 84 | 84 | 0 |
| Whole purchase total | 84 | 80 | 80 | 31 |
| First issue date | 84 | 84 | 55 | 0 |
| All | 252 | 248 | 219 | 31 |

All 252 value spans and all 252 label spans matched their original
positions. The 525 label word occurrences were exact. The extractor
retained the text, script, box, calibrated word and line scores for
the 315 assigned value words and 525 label words. It kept the raw
spellings separate from normalized strings. The original generator
specified day first on year-last dates. Two possible interpretations
of a date can remain even when every character is correct. Preserve
the ambiguity for the caller.

The **primary count of wrong observed values without a linked issue
was zero in both conditions**. A linked issue means an inline issue,
an explicit field ID or a reference to one of that value's word
occurrences. The amount check agreed on 49 totals and returned
inconclusive on 31. These included 17 unsupported tokens, 12 geometry
failures and two segmentation failures. The 31 flags came from 18
different images. The four invalid totals came from just two. Across
all roles the 252 present occurrences used 144 distinct line images.
Treat the 48 receipt pairs as related observations.

Both conditions produced identical extractions and digit checks.
The latter agreed on 228 tokens and were inconclusive on 448. Page
issues rose from 69 to 100 across 55 and 73 pages respectively.
No issue concerned only an anchor without a field or value link.
Every issue was attributable to at least one field. Counting whether
a given field had an unrelated issue elsewhere on its page gives
123 field slots before and 170 after. This is distinct from a
warning about the field itself. No caller display was tested.

## Workload and page outcomes

A complete extraction requires every present role observed with
the entire correct value in place, and no claim at an absent role.
The last two columns additionally require no linked issue on any
observed value. Before enabling amount checks all complete
extractions met that additional requirement.

| Edit, 24 pages and 12 pairs each | Present fields | Correct observations | Complete pages | Complete pairs | Pages without linked issues on observed values | Pairs without those issues |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Value changes | 72 | 66 | 18 | 9 | 10 | 5 |
| Role changes | 60 | 51 | 17 | 7 | 12 | 5 |
| Distractor changes | 72 | 64 | 16 | 8 | 8 | 4 |
| Target absent | 48 | 38 | 14 | 7 | 12 | 6 |
| All | 252 | 219 | 65 | 31 | 42 | 20 |

The 65 complete extractions do not imply 65 correct transcripts.
The underlying recognizer got all words and lines right on just
58 pages. All 768 crop occurrences passed both content checks.
Of 2,980 emitted words, 2,976 matched an original position and
2,930 were correct. All 432 unique observed crops and their scores
matched the archived hashes. A changed crop version or geometry
invalidates the exercise.

## Handoff

* **Reader** should preserve the reason for withholding a value.
  An unsupported token, ambiguous date and an actual different reading
  have different meanings. Test wrong but syntactically valid amounts
  before deciding whether additional review is useful.
* **Gateway** checked the same bare JSON bytes supplied to Reader.
  The local harness joined the model's words and supplied the archived
  crop version. No model emitted native JSON or usage here. The
  [pilot requirements](../docs/ACCEPTANCE.md) remain open.
* **Bengali AI** used the original detector and confidence artifacts.
  Keep the original text and both score levels. No new inference,
  calibration, service, credential use or deployment.

## Reproduction

Use the [collector](../eval/reader_fields92.py), [local adapter](../eval/reader_fields92_adapter.py)
and [scorer](../eval/reader_fields92_metrics.py) at `1b3ad56`.
Use the original private lab paths and a new private output directory
outside Git. Python 3.12.3 with Pillow 10.2.0 reproduced the stage.
The adapter pins 22 Reader sources and one Gateway source, and
verifies the prepared pixels and versions for every occurrence.

```sh
umask 077
SOURCE=d5702134c5e2a03c37041158438eb6da668b94872e7565346c23ec64ecdf57db
python3 -IB eval/test_reader_fields92_adapter.py
python3 -IB eval/test_reader_fields92.py
python3 -IB eval/reader_fields92.py "$L" "$READER"
RECEIPT=$(python3 -IB eval/reader_fields92.py "$L" "$READER" \
  --gateway "$GATEWAY" --source "$SOURCE" --out "$OUT")
python3 -IB eval/reader_fields92_metrics.py "$L" "$READER" "$OUT" "$REPORT" \
  --source "$SOURCE" --receipt "$RECEIPT"
```

The local collection took 19.26 seconds, including historical
preparation and two checks per page. The receipt includes elapsed
time. A separate standard-library implementation verified the
occurrences and issue accounting. All 558 compared aggregate
counters matched. This audit checked recorded pixel comparisons
without recomputing the underlying shape search.

| Record | Revision or SHA-256 |
| --- | --- |
| Original Reader preparation | `0f0e18cd95a66b09354f01d116af5885a710526d` |
| Reader extraction | `704f61294ba2170a9d6bcdff672d9d7be24a6640` |
| Gateway bare parser | `fd8ddc6abbec4001f688538f909dbd7ce48a84eb` |
| Frozen records | `7165f8124e87bc966eb8d4757b59d1d3ddb28a219fdeecc8cbcec4df70b2c581` |
| Collection receipt | `a3cce23360e916b1ceb548f7b8588b18f947ac19afc881a19c8db2cc6971e542` |
| Aggregate report | `ba647ecfb5ac1fec96263249c17419da95bc004bfea1d3c19340477e5caa307a` |
| Independent check | `93f93e8f3691a507f40ebc36165372d59d96d769795c0930a3cd0e9e3dc4bb4c` |
