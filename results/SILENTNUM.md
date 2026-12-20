# Silent numeric errors · no field format is a practical catch

**Keep the current models and routes. No field format is a practical catch for these errors.**
On the locked [Pages 106](PAGES106.md) panel, re-analysed without a new read, the field
formats a caller could know are not a practical catch for the wrong numeric readings that no
text rule can see. The two formats the Pages 106 open question named — one digit script and a fixed length
— referred none of the 18 silent errors in the original arm. The one rule that referred all
of them, "the field must mix scripts," referred 235 of the 360 correct numbers. A narrow rule
for an alphanumeric code that must keep its letter caught 2 of the 18 at no cost. A silent
error reads as an ordinary single-script number, and nothing on the emitted text or a simple
field format separates it from a correct number.

This re-analysis reused the frozen Pages 106 observations and the locked score; no model read
anything new. The per-token alignment was rebuilt with the harness's own matching and checked
against the locked token counts before any new number was computed; the analysis refuses to
run if that check fails.

## The silent errors, counted again

A silent error is a wrong numeric reading written in one digit script with no letter. The
recount reproduces Pages 106: 18 in the original arm and 19 in the copy.

| Token label | What changed | Field role | Original | Copy |
| --- | --- | --- | --- | --- |
| `switch_in_run` | digit script normalised, values kept | id | 13 | 14 |
| `switch_in_run` | digit value changed, `৪` read as `8` | amount | 2 | 2 |
| `switch_in_run` | digit value changed, `৪` read as `8` | id | 1 | 1 |
| `one_letter` | the letter read as a digit | a code | 2 | 2 |
| **Total** | | | **18** | **19** |

Thirteen or fourteen of the silent errors are pure script normalisations: the reader kept the
digit values and wrote them in one script. Three are the `৪`↔`8` lookalike read as a changed
digit value. Two are codes whose letter became a digit.

## What a caller's field format catches

Each rule is a predicate a caller applies to the emitted reading. "Correct" is the cost:
correct numeric words the rule would send to review, out of 360 in the original and 359 in
the copy.

| Caller's expectation | Silent, original | Correct, original | Silent, copy | Correct, copy |
| --- | --- | --- | --- | --- |
| one digit script | 0 of 18 | 125 of 360 | 0 of 19 | 124 of 359 |
| a fixed length | 0 of 18 | 0 of 360 | 0 of 19 | 0 of 359 |
| the field must mix scripts | 18 of 18 | 235 of 360 | 19 of 19 | 235 of 359 |
| an alphanumeric code keeps its letter | 2 of 18 | 0 of 360 | 2 of 19 | 0 of 359 |

The first two rows are the formats the Pages 106 open question asked about. Both refer no
silent error. "One digit script" is the Pages 106 `mixed` rule turned around: it refers the
mixed readings, and a silent error is single-script, so it passes. "A fixed length" sees
nothing, because a script normalisation and a lookalike digit keep the token's length. The
third row is the only rule that sees every silent error, and it is unusable: it refers 235 of
the 360 correct numbers. The fourth row catches the two letter-to-digit errors for free, but
only for fields a caller already knows are alphanumeric, and only 2 of the 18.

## Why no format reaches them

At inference a caller sees the reading, not the reference. A silent-error reading and a
correct single-script number are the same kind of object: a valid number in one digit script.
The script normalisations keep the digit values, so no length, pattern or checksum rule can
detect a change of script. The `৪`↔`8` errors change a value, which a checksum would catch,
but these fields are random ids and amounts with no checksum. A reading that dropped its
letter looks like an ordinary number; only a rule that knows the field should hold a letter
can notice the loss.

The panel's references mix digit scripts, which is the Pages 105 and 106 risk design. The
silent errors appear when the reader normalises a mixed token to one script. In a field that
is genuinely one script, a cross-script lookalike error would leave the reading mixed, and the
Pages 106 text rules already refer those. The silent-error problem is therefore concentrated
in mixed-script fields, and for those a single-script format expectation refers the correct
readings too.

## What this does and does not show

* This answers the Pages 106 question about an expected field format with a negative result
  for this panel. It does not test a second reading or a rendering of the digits.
* No new read was done. The findings rest on the locked Pages 106 observations and score.
* "An alphanumeric code keeps its letter" uses the reference label only to mark which fields
  are alphanumeric, standing in for the template knowledge a real caller owns.
* The panel's errors are cross-script. A digit misread as a different digit in the same
  script would look just as ordinary and is equally out of reach of a format, but this panel
  does not produce that kind.
* Referral volumes here reflect a panel built from risky tokens. They say nothing about review
  load on real documents.

## What remains

The evidence a text rule and a field format do not have is the pixels of the digit. A second
look at the digit crop, or a comparison of the reading with a rendering of itself, is the
remaining no-read direction; it has to match the script-dependent font and the exact size, and
the lookalike pairs are exactly what the reader confuses, so it is a study of its own with a
protocol, not a quick filter. A second reading is the other direction and needs a new protocol.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The harness rebuilds the
alignment from the locked stage and the frozen run and refuses to analyse unless it reproduces
the locked token counts exactly.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/silentnum.py` | `b0b6b63c2a1cc6ca1f69e110f8fc08f24f7b704795e713a980774df0bbd03d68` |
| Stage `pages.jsonl` | `41e13b4a8e24ccfc4eccaaf19ef4b5e26e2b3d1c5219694a96ccb56da8c14eaa` |
| Stage `references.jsonl` | `b4b28b27dfffb9df2e55791595b0136bd6933c799ff7bb892683fe434077697a` |
| Blind crop manifest | `8a9c2c0940ea42795afb6cb02df1ce553fd05426946626a1d91dd6fcd724bdbc` |
| Observations `observations.jsonl` | `23a283d387803841c6d7802b0bd78db07ebf3d40a5f821b8a018f8082a1343f1` |
| Locked score `scores/pages106.json` | `4c93477cb6534c3c30764c6aa5ca68db8a3afcc0366b4f9a4b4dcadbd986d059` |

The command is `python3 eval/silentnum.py analyze` with the stage, run and score paths. The
unit checks are `eval/test_silentnum.py`.

## Open questions for a separate request

* Can a second look at the digit crop, or a comparison of the reading with a rendering of
  itself, catch the single-script errors that this study shows a format cannot?
* On real documents, how often is a numeric field genuinely mixed-script, and do the silent
  errors concentrate there?