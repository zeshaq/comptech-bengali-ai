# Pages 106 protocol · text rules that refer risky numeric readings

Written on 19 December 2026 before any page of this panel was rendered
or read. This is a development measurement. It cannot qualify a model
or a review rule and is not the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 105](PAGES105.md) left a silent numeric error on three of four
pages, and word scores did not separate right from wrong. Can a rule
that looks only at the reader's own text refer those errors on new
pages, and how many correct numbers does it refer with them?

## Rules, fixed before this panel

A rule sees one emitted word and nothing else. It never sees the
reference, the image, a score or the layout. Only words containing a
digit can be referred.

| Rule | Refers a numeric reading that |
| --- | --- |
| `mixed` | contains digits of both scripts |
| `lookalike` | has 0, ০, 8 or ৪ directly beside a digit of the other script |
| `lettered` | contains an ASCII letter |
| `odd_letter` | contains a lower-case ASCII letter or a capital O |

| Policy | Refers when |
| --- | --- |
| `none` | never. The Pages 105 condition. |
| `broad` | `mixed` or `lettered` |
| `narrow` | `lookalike` or `odd_letter` |

The rules were chosen after reading the Pages 105 errors. On those
pages, in the original arm, `broad` referred 34 of 53 wrong numeric
words and 194 of 355 correct ones, and `narrow` referred 32 wrong and
17 correct. Those figures are in sample and are not evidence. Nothing
is fitted or changed on this panel.

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model, arms | Unchanged from [Pages 104](PAGES104-PROTOCOL.md): the same pinned Reader revision, the frozen `syllable-27` scratch reader, the lossless `png` original and one upright `jpeg` copy at quality 78. |
| Pages | 48 new pages. The four Pages 104 layout families and the same typeface grid, with new draws of words, numbers and positions from a new seed. No page of the earlier panels is reused. One row and two numeric tokens coincide with them by chance. |
| Tokens | The Pages 105 token rules and labels applied with a new seed: `single`, `switch_in_run`, `switch_at_mark`, `one_letter` and `letters`. |
| Freeze | As before. A new stage, a new lock and one read of the blind crops. |

## Counts, reported separately for each arm and policy

1. For numeric reference words: wrong and referred, wrong and not
   referred, correct and referred, correct and automatic, and not
   located. Also by token label and for each single rule.
2. Referred words that are not numeric in the reference, and referred
   extra words.
3. Pages with any referral, pages with a silent numeric error after
   referral, and pages that are complete with no referral, from the
   [pilot ledger](../docs/PILOT-SCORING.md) with word-scoped notices.
4. The wrong numeric readings that no rule here can see: one digit
   script and no letter.

Also report the Pages 104 and 105 counts under `none` on this panel:
words exact and in position, complete pages and exact words by token
label, as a replication on new pages.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no rule change after the
lock. Follow-up ideas go to a separate request. The proposed 500-page
release set stays sealed.

## Known limits

The panel contains no legitimate lower-case letter and no capital O
inside a code, and its letters exclude digit lookalikes. The cost of
`odd_letter` in correct words is therefore zero by construction and
must not be read as a measurement. The share of risky tokens is set by
the generator and is far higher than in real documents, so referral
volume here says nothing about real review load. Invented pages,
pinned typefaces, clean rasters, one read. A referral here is a
computed label. No caller saw a notice.
