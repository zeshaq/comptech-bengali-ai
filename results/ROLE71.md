# Which receipt line is still current?

**The learned selector passed 13 of 96 receipt groups, up from three
for the fixed rules.** Google Gemma led with 22. All ten methods are
unsuitable for automatic extraction. Even the conservative agreement
rule made 24 false claims and missed 542 of 672 supported fields.
The numbers here measure selection on clean, invented Bengali text.
They give no estimate for scanned documents or people’s records.

Each eight-line page contains two candidate claims for each of three
fields, plus two unrelated lines. Select the original receipt number,
final purchase total and first issuance date only when there is exactly
one current claim. Repeated current claims with the same value still
require abstaining. For each source an author changed one field, then
reversed each ordering, giving four pages per source. A group passes
only if all 12 choices, including every required abstention, are right.

## Paired decision

The [frozen primary comparison](../llm-eval/gemma/ROLE71-METHOD.md)
was the average of three CNNs versus the earlier lexical rules. There
were 12 gains, two losses and one shared complete group. The change
was **+10.42 percentage points** with a paired 95% interval from
+3.13 to +18.75. Resampling used 5,000 draws of 96 whole groups
with replacement under Random(7101) and nearest ranks 125 and 4,875.

On 480 fields without exactly one current claim, the ensemble removed
134 false assertions, added 82 new ones and repeated 86. It passed the
net reduction criterion but failed a stricter check for any new error.
The entire net benefit came from absence. False claims dropped by 68
on absent fields and rose by six on conflicts and ten on duplicates.
Retain the rules as a control. These results do not justify substituting
the learned reader in a workflow.

| Reader | Groups /96 | Pages /384 | Decisions /1,152 | Supported /672 | False /480 | Absent /192 | Conflict /144 | Duplicate /144 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always withhold | 0 | 36 | 480 | 0 | 0 | 0 | 0 | 0 |
| Rules | 3 | 38 | 542 | 282 | 220 | 112 | 60 | 48 |
| Logistic | 8 | 68 | 676 | 330 | 134 | 88 | 26 | 20 |
| CNN 1217 | 14 | 88 | 686 | 378 | 172 | 44 | 70 | 58 |
| CNN 1218 | 17 | 98 | 710 | 388 | 158 | 38 | 66 | 54 |
| CNN 1219 | 11 | 70 | 668 | 370 | 182 | 56 | 70 | 56 |
| CNN mean | 13 | 84 | 708 | 396 | 168 | 44 | 66 | 58 |
| Agreement | 1 | 52 | 586 | 130 | 24 | 12 | 10 | 2 |
| Google Gemma | 22 | 194 | 915 | 604 | 169 | 82 | 75 | 12 |
| Comptech Gemma | 14 | 144 | 830 | 622 | 272 | 120 | 125 | 27 |

The first four counts are successes, the last four are errors.
The strict [parser](../llm-eval/gemma/line_roles_metrics.py) also
checks typed evidence at the exact selected position. All 768 Gemma
responses parsed and stopped within the cap. No method selected an
untyped line on a supported field. Google omitted 67 supported values
and selected the wrong role once. Comptech omitted 45 and chose the
wrong role five times. The CNN mean omitted 250 and chose the wrong
role 26 times. The rules omitted 318 and chose the wrong role 72 times.

## Paired edits and line order

Each column below counts both states correct in the same order on
the edited field, out of 24 pairs per kind. A value swap keeps the
correct line and changes its literal. Exchanging roles moves the line
and changes the literal. In either case require the correct original
line and literal in both states. The six status edits require a change
between a unique answer and withholding.

| Reader | Swap roles | Swap values | Withdraw | Reinstate | Create conflict | Resolve conflict | Create duplicate | Resolve duplicate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules | 16 | 10 | 2 | 4 | 6 | 0 | 0 | 6 |
| CNN mean | 10 | 20 | 10 | 10 | 2 | 2 | 8 | 6 |
| Google | 22 | 24 | 9 | 12 | 10 | 11 | 13 | 12 |
| Comptech | 23 | 24 | 6 | 8 | 4 | 3 | 12 | 7 |

On the 192 edit pairs, both unchanged fields remained correct in both
states 48 times for rules, 76 for the CNN mean, 117 for Google and 90
for Comptech. The corresponding complete-pair counts were 6, 26, 73
and 42. Reversal checks map line i to 9 − i and compare literals.
The rules and small models mapped all 576 pairs consistently, including
wrong choices. Google mapped 464, Comptech 455. Google was correct in
just one order on 99 pairs, Comptech on 94. The CNN mean was correct
in both orders on 354, the rules on 271.

## Author separation and limitations

The [training author](../llm-eval/gemma/role71_train_data.py) supplied
40,320 training pages and 4,032 development pages. After stripping
positions, values and repeated forms, training used 2,707 distinct
typed phrases, 1,239 current. Each received the same weight.
Development used 987 distinct phrases with no training overlap.
On that internal set the logistic model completed 2,596 pages, the
CNN mean 2,229 and the rules 670. None of those scores selected the
fits. All three final 60-epoch models were kept.

A separate author built the [transfer panel](../llm-eval/gemma/ROLE71-EVAL.md)
without seeing the training wording. An independent Bengali review checked
all 2,304 candidate lines before inference. Some line length cues remain.
The panel contained 436 distinct typed phrases. One matched training
exactly in eight occurrences across two groups. None matched internal
development. Two unseen characters affected 60 occurrences.
A [post-score sensitivity check](../llm-eval/gemma/role71_overlap.py)
excluded both touched groups. The same 12 gains and two losses remained
among 94 groups, +10.64 points (95% interval +3.19 to +18.09). Neither
this exclusion nor the secondary results changed the primary comparison.
All intervals condition on these authored patterns and fixed readers.

## Runtime and evidence

Each CPU CNN had 51,937 parameters and took 109.20, 101.11 and 98.80
seconds to fit at seeds 1217–1219. The logistic fit used 7,103 terms
and 0.43 seconds. On one CPU thread, parsing, encoding, scoring every
occurrence with all small readers and deciding all 384 pages took
3.52 seconds combined, excluding weight load, file I/O and replay.
The small readers exploit the controlled candidate grammar.

The full-page checkpoints used the same [Gemma revisions](../docs/MODEL-OPERATIONS.md#gateway-eligibility),
detailed Bengali instructions, greedy schema decoding, no thinking,
batch four, 128 generated tokens and identical inputs of 189,414 tokens
per reader. Each ran separately across two L40S cards in isolated vLLM
0.35.0. Each device peaked at 40,333 MiB used and retained at least
5,126 MiB free in sampled readings. The two full-page readers see more
input and perform a different computation from the small classifiers.

| Model | Load s | Warmup s | Generation s | Pages/s | Generated tokens | Batch p50 / p95 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google | 55.70 | 2.48 | 171.65 | 2.24 | 9,990 | 1.803 / 1.818 |
| Comptech | 53.67 | 2.53 | 170.86 | 2.25 | 11,225 | 1.775 / 1.816 |

[CPU replay](../llm-eval/gemma/ROLE71-REPLAY.md) matched every token
path, compact probability and choice. A separate implementation verified
the raw hashes, all typed spans, all ten group, page, support and false
claim totals, the paired interval and the new and removed errors.
No external API, document transfer or change to Reader, Gateway or
published weights was involved.

| Private receipt | SHA-256 |
| --- | --- |
| Training stage | `784de0b0df9bed24b83d0521efb4775686d2d40fa4ac4a18ac7549611d084b2d` |
| Independent test | `9a53589f647509aa5db05cad2b6497cc4628f41e8c9d31db65c2c2f3cd334ee4` |
| Small models | `0947583305c88c89da958c7448fff62b141bdbc04dbac0255c3d66a707cbe5d0` |
| Inference plan | `1e5920d45c88c6676787b9deb7402e322f34b74d3ba4e938bd5e7a5c495dffd7` |
| All answers | `aab6838461f5095d141cf878563b0ca295176af7fae59690e39c1fdae40a7615` |
| Score | `2eafdd1119b33fc87a7d53785166245af9ff94f420e3c3b9ceabe768c80c5c1a` |
| Overlap check | `5c833f3c47ff6e1a751dcff783bd3c7379408f24de66f91506eea0cc3738b745` |
