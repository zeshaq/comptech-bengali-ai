# Training with ordinary word spacing helps uneven lines but hurts compact ones

**The varied model got 3,199 of 4,096 ordinary lines exactly divided,
up from 2,961.** It gained 497 correct partitions and lost 259,
a change of +5.81 percentage points [3.88, 7.64]. Most of the net
gain came from uneven lines. On compact lines it made more false cuts.
It also joined more genuine code pairs. The improvement in complete
pages is uncertain.

Use varied spacing for further research alongside the compact control.
Keep both out of service. The next question is whether a model can
detect *which gaps* require local context while preserving ordinary
compact text and separately located codes.

## Design and independence

The [frozen protocol](PRINT-SPACING59.md) follows the
[wide-identifier study](PRINT-TRACKING.md). Both arms replayed 63,370
prior examples and the same 8,192 code presentations. They added 1,024
new ordinary lines with four views each. Control saw each compact
version four times and Varied saw compact, middle, narrow and uneven
spacing. Only whole words moved. Both arms started from the same
weights and used the same shuffles, flags, targets, 75,658 presentations
and 1,319,625 valid candidates per epoch. The earlier Expanded model
had fewer training examples. Use it as a descriptive baseline.

The independent synthetic development set had 256 sources with 4,096
ordinary lines, 1,024 target lines and 256 blanks. All 5,376 distinct
bands ran through three boundary methods and three frozen mixed-script
readers, with no lexical hints. Readers shared the same partitions.
A correct partition requires every word boundary and no extra cuts
with ordered IoU ≥ 0.5 box matches. Lines with detection failures
remain in the denominator. All reported 95% intervals resample
whole sources 2,000 times, keeping the readers and page reuse together.
They do not estimate variation across repeated boundary training runs.

## Where boundaries changed

Each row below has 1,024 ordinary lines. The first four rows divide by
spacing and the next four divide the same panel by content. The two
error columns count individual gaps, so a line can contribute more
than once. A missed cut combines words. A false cut splits a word.

| Group | Control | Varied | Change in points, 95% interval | Missed cuts | False cuts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 991 | 930 | −5.96 [−7.91, −4.00] | 0 → 0 | 35 → 103 |
| Middle | 853 | 880 | +2.64 [0.00, +5.28] | 72 → 23 | 133 → 144 |
| Narrow | 544 | 629 | +8.30 [+5.47, +10.94] | 453 → 295 | 379 → 324 |
| Uneven | 573 | 760 | +18.26 [+14.94, +21.39] | 437 → 179 | 68 → 142 |
| Bengali | 934 | 977 | +4.20 [+2.05, +6.25] | — | — |
| English | 583 | 670 | +8.50 [+4.20, +12.40] | — | — |
| Mixed | 713 | 752 | +3.81 [−0.68, +8.01] | — | — |
| Amount line | 731 | 800 | +6.74 [+4.10, +9.47] | — | — |

Varied changed 1,097 ordinary partitions. Of the 11,776 true spaces,
it missed 497 compared with 962 for Control. It recovered 535 and
missed 70 previously correct ones. It introduced 471 false cuts while
removing 373, raising the total from 615 to 713. Outcomes improved in
158 source groups, worsened in 63 and tied in 35. The four typeface
counts, each out of 1,024, were Sans 722 → 733, Sans Bold 652 → 809,
Serif 803 → 823 and Serif Bold 784 → 834.

| Ordinary word role | Missed boundary before word | False cuts inside word |
| --- | ---: | ---: |
| Compound | 50 → 15 | 104 → 84 |
| Heading | 179 → 54 | 94 → 106 |
| Item | 444 → 302 | 119 → 154 |
| Modifier | 201 → 104 | 210 → 313 |
| Integer | 30 → 8 | 3 → 4 |
| Price | 22 → 7 | 21 → 8 |
| Stock reference | 36 → 7 | 64 → 44 |

The three ordinary numeric roles together had 1,536 word locations.
Their joins fell from 183 to 82, splits from 86 to 55 and correctly
isolated words rose from 1,288 to 1,410.

## Code preservation

A pair requires two isolated code matches. An isolated region must
touch its word's ink and no other word's ink. The counts below use
the 512 single and 512 paired layouts once each.

| Measure | Expanded | Control | Varied |
| --- | ---: | ---: | ---: |
| Split singles | 6 | 5 | 8 |
| Isolated singles | 497 | 483 | 496 |
| Joined pairs | 9 | 8 | 13 |
| Isolated pairs | 495 | 479 | 490 |
| Line with a code touching another non-code word | 18 | 50 | 20 |
| Whole target partition correct | 966 | 947 | 970 |

Varied lost one old join and created six on previously separate,
exact pairs. It resolved two splits and introduced five. Fewer contacts
with surrounding words helped isolation despite the new joins. On the
three readers combined, Control → Varied increased isolated and exact
singles from 1,378 to 1,411 and pairs from 1,437 to 1,470, each out of
1,536. In a separate diagnostic the independent reviewer found that
37 of 39 joined readings under Varied gave the exact concatenated
digits. Of those, 35 had a raw score of at least 0.99. Such readings
still lose their separate field identities. The
[replay](../eval/printed_join_diagnostic.py) found that 17 of 18
readings of newly merged pairs gave the exact concatenation with a
score of at least 0.99. For 507 of 512 full codes
the reference ink width after normalization exceeded the reader's
248-pixel content budget. None of the separate codes exceeded it.

## Reading and placement

The three readers used one observation per method and band. A page
combines four ordinary bands at the same spacing, one target and one
negative. Every positive band occurs on four page maps and each blank
on 16. Thus the 4,096 maps give 12,288 page observations. They test
placement of provided crops. They contain no page detector.

| Measure | Control | Varied | Total | Change in points, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Exact ordinary lines | 8,644 | 9,301 | 12,288 | +5.35 [+3.51, +7.15] |
| Correct ordinary words | 40,614 | 42,810 | 47,616 | +4.61 [+3.76, +5.46] |
| Correct target words | 16,292 | 16,436 | 16,896 | +0.85 [+0.30, +1.46] |
| Exact ASCII amount | 1,347 | 1,476 | 1,536 | +8.40 [+5.29, +11.45] |
| Exact Bengali amount | 1,344 | 1,425 | 1,536 | +5.27 [+2.95, +7.84] |
| Placed words correct | 227,624 | 236,984 | 258,048 | +3.63 [+3.00, +4.26] |
| Fully correct pages | 3,657 | 4,047 | 12,288 | +3.17 [−0.24, +6.63] |

All three methods left 128 plain and 128 ruled negatives empty for
each reader. Varied gained 14,284 placed words but lost 4,924. It
gained 1,570 complete pages and lost 1,180. Per reader the placed-word
changes were 75,824 → 78,952, 75,832 → 78,944 and 75,968 → 79,088 of
86,016. The page changes were 1,213 → 1,352, 1,207 → 1,322 and
1,237 → 1,373 of 4,096. Even with Varied, 7,009 page failures were
due solely to ordinary lines.

| Measure across placements | Expanded | Control | Varied |
| --- | ---: | ---: | ---: |
| Correct | 223,824 | 227,624 | 236,984 |
| Missed | 13,164 | 15,228 | 8,376 |
| Located but wrong | 21,060 | 15,196 | 12,688 |
| Extra regions | 24,792 | 10,344 | 10,644 |
| Wrong among scores ≥ 0.99 | 40,280 / 260,032 | 19,744 / 242,504 | 19,408 / 250,940 |
| Exact digit sequences / 36,864 | 31,000 | 33,764 | 34,860 |
| Complete pages / 12,288 | 1,697 | 3,657 | 4,047 |

Digit-sequence credit does not require the surrounding punctuation.
On distinct bands across readers, only 2,912 of 3,156 digit sequences
starting with zero were correct with Varied, up from 2,800. No script-only
difference accounted for this gain. None of 58,134 common rectangles
between Control and Varied changed text. In 9,208 the raw CTC score
changed. Even at a fixed box this score depends on the execution batch.

## Timing and verification

One offline L40S trained each head for 4,144 updates. The frozen encoder
pass took 3.919 and 3.913 seconds. Fitting took 27.575 and 34.163
seconds, with 2,428 MiB allocated and 4,202 MiB reserved at peak.
Per reader the sum across 168 batches of 32 bands was 42.330, 42.314
and 42.409 seconds, including image loading, foreground and all three
methods. Inference peaks were 368 MiB allocated and 1,570 MiB reserved.
These composite timings cannot isolate the marginal speed of one head.

The [fit receipt checks](../finetune/printed_words/spacing59_lock.py)
and [blind runner](../finetune/printed_words/read_spacing59.py) were
frozen before inference. Before scoring a call-site correction passed
panel size and prediction pins by name. The [verifier](../eval/print_spacing59_study.py)
at `6c5d5e5` checks all transfers and runtime evidence. Strengthening
UTC and peak-memory checks changed only the verifier source hash in
the score. Independent reconstruction agreed on 48,384 prediction rows,
8,136 method counters, 1,048 paired counters and all 58 paired estimates
with intervals. The three recorded geometry digests agree per method
across seeds. Raw gap logits were not exported for independent replay.
Use the [source protocol](PRINT-SPACING59.md) environment and run
`python3 -B eval/print_spacing59_study.py "$LAB" | sha256sum`.

| Private evidence | SHA-256 |
| --- | --- |
| Model lock | `faef16a1cbd917ee3fa3a939a206499f357bbd499b77bef8ec2baf8199dfb487` |
| Verified score | `c2e1fa1bc8710b3e5d5e2a6ac909763363a9f2716118f26a7110505f6f9824c8` |
| Paired join diagnostic with study 52 | `4a4891435c036edae7b695f5a56d49e3c3ed5ed2f6377849c3d6b2eca2f05c46` |
