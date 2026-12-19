# Bengali AI decisions

Record a date, decision, rationale, evidence, owner and what would
change the decision. Keep predictions and individual source details
in private storage.

## 19 December 2026 · Keep both referral rules as measurements only

The [text rules](../results/PAGES106.md) left a silent numeric error on
about two pages in five. The [sharpness rule](../results/PAGES109.md)
caught three of 15 error pages at the blur knee. Neither is proposed to
Reader. Each was fixed on earlier readings and tested once on a new
panel. Reopen with a rule that sees more than the text, or a sharpness
measure that accounts for stroke weight, and a new panel.

## 19 December 2026 · Report withheld pages apart from referrals

An offline page study has no caller-visible notice. [Pages 104](../results/PAGES104.md)
therefore records every observed page as automatic and fixes referrals
at zero. Pages the Reader path cannot prepare or validate are counted
as withheld, with no credit and no coverage for their numbers. This
follows the [pilot scoring](PILOT-SCORING.md) rule against inferring a
notice from a missing result. Revisit when a native Reader response
with real notices can be scored.

## 18 December 2026 · Preserve digit spelling

Bengali AI reports exact text and digit-value agreement separately.
Converting an identifier to an integer loses leading zeroes. Translating
digits before scoring can hide a change of script.

| Reference | Reading | Expected interpretation |
| --- | --- | --- |
| ০১২৩ | ০১২৩ | Exact |
| ০১২৩ | 0123 | Same decimal sequence, different script |
| ০১২৩ | ১২৩ | Missing leading zero |
| ৫০০ | ৫৫০ | Changed value |

Use [the paired scoring check](../eval/test_handwriting_schedule.py)
as a starting point. For a new rule, add its failing example first.
Keep the original string available even if a caller requests an ASCII
display. Revisit display policy with Reader before any change.

```bash
PYTHONPATH="$PWD/eval" python3 -B -m unittest eval.test_handwriting_schedule
```

## 18 December 2026 · Keep the current models

The [handwriting comparison](../results/BONG76.md) had no exact pages.
The [printed boundary trial](../results/PARTITION89.md) merged previously
correct code pairs. Keep these candidates offline. Reopen with new
independent evidence under the [acceptance proposal](ACCEPTANCE.md).
Retain the previous model, preprocessing and scorer as the rollback set.
