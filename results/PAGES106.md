# Pages 106 · text rules that refer risky numeric readings

**Keep the current models and routes. Neither rule is ready to adopt.**
On 48 new pages with the [Pages 105](PAGES105.md) tokens, a rule that
reads only the emitted text caught a little over half of the wrong
numeric readings. The narrow rule referred 26 of 48 wrong numbers and
21 correct ones. The broad rule referred 30 wrong numbers, 205 correct
ones and every page. Under either rule about two pages in five still
carried a numeric error that nothing flagged. Those errors read as an
ordinary number in one script, and no rule on the text alone can see
them.

The [protocol](PAGES106-PROTOCOL.md) fixed the rules from the Pages 105
errors before this panel was rendered. The panel was locked before the
single read on 19 December 2026. Nothing was rerun.

## Rules on the original arm

| Policy | Wrong numeric words referred | Wrong, not referred | Correct numeric words referred | Pages with a referral | Pages with a silent numeric error | Complete pages with no referral |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | 0 of 48 | 48 | 0 of 360 | 0 of 48 | 35 of 48 | 11 of 48 |
| `broad` | 30 of 48 | 18 | 205 of 360 | 48 of 48 | 18 of 48 | 0 of 48 |
| `narrow` | 26 of 48 | 22 | 21 of 360 | 32 of 48 | 20 of 48 | 6 of 48 |

## Rules on the JPEG arm

| Policy | Wrong numeric words referred | Wrong, not referred | Correct numeric words referred | Pages with a referral | Pages with a silent numeric error | Complete pages with no referral |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | 0 of 49 | 49 | 0 of 359 | 0 of 48 | 35 of 48 | 11 of 48 |
| `broad` | 30 of 49 | 19 | 204 of 359 | 48 of 48 | 18 of 48 | 0 of 48 |
| `narrow` | 26 of 49 | 23 | 20 of 359 | 31 of 48 | 20 of 48 | 6 of 48 |

Resampling pages gives 95% intervals for silent pages of 60.42–85.42%
under `none`, 25.00–52.08% under `broad` and 27.08–56.25% under
`narrow`, in both arms. No rule referred a word that is ordinary in
the reference. Every reference word was located.

| Single rule | Wrong referred, original | Correct referred, original | Wrong referred, JPEG | Correct referred, JPEG |
| --- | --- | --- | --- | --- |
| `mixed` | 16 | 125 | 16 | 124 |
| `lookalike` | 14 | 21 | 14 | 20 |
| `lettered` | 14 | 80 | 14 | 80 |
| `odd_letter` | 12 | 0 by construction | 12 | 0 by construction |

| Token label | Words | Wrong, original | `broad` referred | `narrow` referred | Correct words `broad` referred | Correct words `narrow` referred |
| --- | --- | --- | --- | --- | --- | --- |
| `single`, control | 155 | 0 | 0 | 0 | 0 | 0 |
| `switch_in_run` | 109 | 28 | 12 | 10 | 81 | 21 |
| `switch_at_mark` | 48 | 4 | 4 | 4 | 44 | 0 |
| `one_letter` | 48 | 6 | 4 | 3 | 42 | 0 |
| `letters` | 48 | 10 | 10 | 9 | 38 | 0 |

The label table is for the original arm.

**Errors no rule here can see.** 18 wrong numeric readings in the
original arm and 19 in the copy had one digit script and no letter: 16
and 17 switched tokens read wholly in one script, and two lettered
codes in each arm whose letter became a digit. A rule that reads only
the text cannot tell them from a correct number.

**Extra words.** The reader split two lettered codes in each arm and
emitted two extra numeric words. `broad` referred one of them and
`narrow` neither.

## Replication of Pages 104 and 105 on new pages

| Count | Lossless original | JPEG, quality 78 |
| --- | --- | --- |
| Lines found by Reader | 540 of 540 | 540 of 540 |
| Words exact and in position | 1,848 of 1,911 (96.70%) | 1,848 of 1,911 (96.70%) |
| Complete pages | 11 of 48 | 11 of 48 |
| Numeric words exact | 360 of 408 | 359 of 408 |
| Ordinary words exact | 1,488 of 1,503 | 1,489 of 1,503 |

| Token label | Words | Exact, original | Exact, JPEG | Only the digit script changed | Other wrong text |
| --- | --- | --- | --- | --- | --- |
| `single`, control | 155 | 155 | 155 | 0 and 0 | 0 and 0 |
| `switch_in_run` | 109 | 81 | 80 | 17 and 18 | 11 and 11 |
| `switch_at_mark` | 48 | 44 | 44 | 2 and 2 | 2 and 2 |
| `one_letter` | 48 | 42 | 42 | 0 and 0 | 6 and 6 |
| `letters` | 48 | 38 | 38 | 0 and 0 | 10 and 10 |

The Pages 105 picture holds on new pages. The controls were all exact.
All 65 wrong switched tokens across both arms again exchanged Bengali
and ASCII zero, ASCII 8 and Bengali ৪, or both. Lettered codes lost
case, had a zero read as the letter O, or had a letter read as zero.
Every ordinary-word error but one was the sans `j` read as `i` from
[Pages 104](PAGES104.md), 14 times in each arm. Content validation
accepted all 96 page observations. The copy lost one word and gained
one.

## What this does and does not show

* Neither rule made these numbers safe. About two wrong numbers in
  five leave no trace in the text, so the silent page rate stayed near
  40% under both. A rule on the text could only catch them by also
  referring ordinary numbers.
* `narrow` gives nearly the same protection as `broad` for a tenth of
  the correct numbers referred. Its `odd_letter` half has no measured
  cost, because this panel has no legitimate lower-case letter or
  capital O in a code. Its real cost is unknown.
* The in-sample figures from Pages 105 carried over: 34 of 53 then and
  30 of 48 now for `broad`, 32 of 53 then and 26 of 48 now for `narrow`.
* Referral volume here reflects a panel built from risky tokens. It
  says nothing about review load on real documents.
* What remains needs evidence a text rule does not have: the pixels of
  the digit, an expected format for the field, or a second reading.

## Reproduction and private files

Keep the stage, observations and scores owner-only outside Git. The
reader ran once on one reserved L40S with the unchanged
[observer](../finetune/printed_words/observe_confidence.py), tag
`syllable-27`, batch 32. It read 1,080 blind crops in 1.41 seconds.
The commands are those of [Pages 104](PAGES104.md#reproduction-and-private-files)
with `eval/pages106.py` and `test_pages106.py`.

| Item | SHA-256 |
| --- | --- |
| Harness `eval/pages106.py` | `1123c379ff90a8f71e2ad72ba35f89d6eb104c3c2ccf7eca2bcbcb70fecfdf7f` |
| Stage lock | `31a4b83cb39d50645bec64bb5b68fa2ec26021abeb73f944ae40604e5e0fc8e4` |
| Blind crop manifest | `8a9c2c0940ea42795afb6cb02df1ce553fd05426946626a1d91dd6fcd724bdbc` |
| Observer summary | `95e0322678951498b13c1e41918e7eac98abfc3eee0836e1a0d8f34bacb94ed8` |
| Raw score | `32414f14a007544c2535356964c3e465bdc7b5e63ad314a9c12087fa79ba83ab` |
| Score with content validation | `4c93477cb6534c3c30764c6aa5ca68db8a3afcc0366b4f9a4b4dcadbd986d059` |

Content validation changed no count. An independent reviewer checked
the harness before the lock and found no wrong number, leak or protocol
mismatch. Every figure in the tables was checked by script against the
score files. After the read an independent review of this report found
no wrong number and asked for one sentence to be narrowed, which is
done. The notes on error kinds come from a private per-word
listing. No emitted word differed from its normalised Unicode form.

## Open questions for a separate request

* Can a second look at the digit crop, or a comparison of the reading
  with a rendering of itself, catch the single-script errors?
* Does an expected format for a field, such as one digit script or a
  fixed length, catch them where a caller knows the field?
* What does `odd_letter` cost on codes that really contain lower-case
  letters or a capital O?
