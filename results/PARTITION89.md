# Scoring all the spaces together improved lines and lost correct codes

**Retain the existing boundary model.** Joint found all the word
boundaries on 3,367 of 4,096 ordinary printed lines. Varied, the
control, found 3,205. The gain of **3.96 percentage points** had
a paired 95% interval of **2.66 to 5.27**. Joint also put the correct
text in 2,508 more word placements and completed 865 more page readings.
It still lost eight previously correct single identifiers and ten
correct pairs. Five of those pairs became a single region under
every reader. The [advance criteria](../finetune/printed_words/PARTITION89.md)
required preserving all of them.

## What the comparison measures

Each method received the same prelocated line images and proposed
spaces between ink runs. Varied used the [archived classifier](SPACING78.md).
Unary learned an additional score for each gap from its neighbors.
Joint learned a score for each span between two selected boundaries
and chose the highest-scoring complete partition. The two new heads
had the same initial weights, 159,335 parameters, 4,144 optimizer
updates and the same 14 passes over 75,658 training presentations.
No OCR text, expected number of words or form role determined a cut.

The [new synthetic panel](../finetune/printed_words/PANEL89.md)
has 256 source groups, each with sixteen ordinary lines, four
code lines and a blank. Every one of the 16,384 reference spaces
had its own measured candidate. Selecting just those candidates
would have placed all 21,504 words in order at intersection over
union of at least 0.50. This check measures what the foreground
could support. No classifier received that assignment.

All intervals below use 2,000 paired resamples of the 256 sources
with each source's spacings, texts, repeated placements and three
recognizers kept together. The primary comparison is Joint minus
Varied on exact ordinary partitions. Counts for these partitions
require every boundary, no extra cut and correct ordered box
assignment. They ignore text.

| Exact partitions | Total | Varied | Unary | Joint | Joint − Varied | 95% limits, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 4,096 | 3,205 | 3,303 | 3,367 | +162 | +2.66 to +5.27 |
| Compact | 1,024 | 927 | 937 | 960 | +33 | +1.66 to +4.69 |
| Middle | 1,024 | 872 | 904 | 910 | +38 | +1.86 to +5.57 |
| Narrow | 1,024 | 631 | 673 | 686 | +55 | +3.12 to +7.71 |
| Uneven | 1,024 | 775 | 789 | 811 | +36 | +1.56 to +5.47 |
| Bangla | 1,024 | 998 | 1,010 | 1,011 | +13 | +0.39 to +2.34 |
| English | 1,024 | 651 | 686 | 728 | +77 | +4.00 to +11.14 |
| Mixed | 1,024 | 754 | 807 | 802 | +48 | +1.76 to +7.81 |
| Amount | 1,024 | 802 | 800 | 826 | +24 | −0.10 to +4.88 |
| Six-band page maps | 4,096 | 1,593 | 1,821 | 1,955 | +362 | +5.35 to +12.26 |

Spacing and language are two breakdowns of the same ordinary lines.
Joint repaired 292 partitions and broke 130. At the source level,
114 improved, 55 worsened and 87 tied. Unary gained 2.39 points
over Varied (1.07 to 3.74). Joint gained a further 1.56 points
over Unary (0.10 to 3.03). All page maps use the supplied lines
in a fixed order. They do not test finding a line in a new scan.

## Which spaces changed

| Event | Exposure | Varied | Unary | Joint |
| --- | ---: | ---: | ---: | ---: |
| Missed spaces | 16,384 | 527 | 490 | 537 |
| Extra cuts | 87,626 | 769 | 630 | 527 |
| Predicted regions | 5,376 bands | 21,746 | 21,644 | 21,494 |
| Unmatched words | 21,504 | 676 | 596 | 591 |
| Extra regions | 5,376 bands | 918 | 736 | 581 |
| Isolated ordinary numbers | 1,536 | 1,400 | 1,433 | 1,427 |
| Split ordinary numbers | 1,536 | 62 | 28 | 36 |
| Joined ordinary numbers | 1,536 | 91 | 83 | 89 |
| Isolated single codes | 512 | 496 | 488 | 497 |
| Split single codes | 512 | 5 | 8 | 4 |
| Separate pairs | 512 | 484 | 490 | 482 |
| Joined pairs | 512 | 15 | 8 | 17 |
| Pairs containing a split | 512 | 2 | 2 | 0 |
| Bands joining a code to other text | 1,024 code lines | 24 | 31 | 27 |

Across 700 bands with changed cuts, Joint repaired 431 false cuts
and made 189 new ones. It recovered 117 missed spaces and missed 127
new ones. Six pairs merged and four stopped sharing a region. A single code
and a pair can have the same digits, pitch and overall width. Only
the spacing pattern changes. Contact tests can overlap. An isolated
word must match a box by overlap, touch only that box and share it
with no other word. Joint reduced splits of ordinary numbers, yet
89 still shared a predicted region with another word.

| Later minus earlier | Missed spaces | Extra cuts | Pairs joined | Single codes split | Correct placements | Complete page readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint − Varied | +10 | −242 | +2 | −1 | +2,508 | +865 |
| Unary − Varied | −37 | −139 | −7 | +3 | +1,984 | +536 |
| Joint − Unary | +47 | −103 | +9 | −4 | +524 | +329 |

Unary also lost previously correct codes. Compared with Varied,
it recovered seven singles and lost fourteen, recovered twelve
pairs and lost six. Joint recovered nine singles and lost eight,
recovered eight pairs and lost ten. All three readers had the
same gains and losses on these code lines. The new methods do
not supply a safe substitute for a known grouping of digits.

## Positioned text

Each of the three frozen mixed readers saw every predicted region.
A correct word needs the original text-independent box match and
exact NFC spelling. Literal counts agreed. All page words must match
in order, without extra regions. Each positive line appears in four
page maps. The blanks appear sixteen times. We also count distinct
inputs before that reuse.

| Outcome across readers | Total | Varied | Unary | Joint |
| --- | ---: | ---: | ---: | ---: |
| Correct words on distinct bands | 64,512 | 59,102 | 59,598 | 59,729 |
| Isolated correct words | 64,512 | 59,099 | 59,598 | 59,726 |
| Complete ordinary lines | 12,288 | 9,240 | 9,516 | 9,707 |
| Correct words in page maps | 258,048 | 236,408 | 238,392 | 238,916 |
| Complete page readings | 12,288 | 3,726 | 4,262 | 4,591 |
| Exact ordinary numeric words | 4,608 | 4,014 | 4,116 | 4,097 |
| Exact stock identifiers | 1,536 | 1,131 | 1,206 | 1,208 |
| Exact ASCII integers | 768 | 726 | 735 | 723 |
| Exact ASCII prices | 768 | 747 | 747 | 729 |
| Exact Bengali integers | 768 | 708 | 717 | 711 |
| Exact Bengali prices | 768 | 702 | 711 | 726 |
| Exact target code words | 4,608 | 4,327 | 4,345 | 4,318 |
| Isolated correct single codes | 1,536 | 1,384 | 1,363 | 1,387 |
| Both codes separate and correct | 1,536 | 1,452 | 1,470 | 1,446 |
| Exact digit sequences | 9,216 | 8,684 | 8,806 | 8,759 |
| Exact digit sequences with initial zero | 3,108 | 2,909 | 2,929 | 2,906 |
| One initial zero dropped, remaining digit values correct | 3,108 | 6 | 0 | 9 |
| Correct blank results | 768 | 768 | 768 | 768 |

The placement change was +0.97 points (0.59 to 1.34), with 5,960
gains and 3,452 losses. Complete pages gained 7.04 points (4.22 to
10.07), with 1,322 gains and 457 losses. On distinct bands Joint
corrected 1,490 words and lost 863. Among ordinary numeric words
the gains and losses were 161 and 78. For target codes they were
63 and 72. Correct decimal sequences and script-preserving sequences
agreed for all methods. Joint gained 162 digit sequences and lost 75
on ordinary numbers (net +87). It gained 60 and lost 72 on codes
(net −12). All nine missing initial zeroes
were on Bengali integers. Checking only the digits would miss
punctuation errors such as a dropped decimal point.

| Reader and head | Placed words / 86,016 | Exact pages / 4,096 | Exact singles / 512 | Exact pairs / 512 | High-score errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1217 Varied | 78,788 | 1,246 | 457 | 484 | 1,659 |
| 1217 Unary | 79,448 | 1,424 | 450 | 490 | 1,386 |
| 1217 Joint | 79,624 | 1,535 | 458 | 482 | 1,197 |
| 1218 Varied | 78,756 | 1,227 | 464 | 484 | 1,664 |
| 1218 Unary | 79,416 | 1,403 | 457 | 490 | 1,405 |
| 1218 Joint | 79,588 | 1,507 | 465 | 482 | 1,186 |
| 1219 Varied | 78,864 | 1,253 | 463 | 484 | 1,648 |
| 1219 Unary | 79,528 | 1,435 | 456 | 490 | 1,402 |
| 1219 Joint | 79,704 | 1,549 | 464 | 482 | 1,187 |

High-score errors count every wrong emission at 0.99 or higher
on distinct bands. Joint made 3,570 such errors among 62,031
high scores, including 1,599 extra regions and 1,971 wrong matched
words. Varied made 4,971 among 62,813 and Unary 4,193 among
62,494. Joint and Varied shared 20,442 identical boxes. Across
the three readers that gives 61,326 paired scores. The score
changed 4,453 times with no text changes. Unary emitted two
empty strings. Both remain in the counts.

## Device measurements and checks

One isolated L40S ran the two new fits in sequence. Unary spent
41.73 seconds in optimization and 50.14 seconds in the process
measurement. Joint took 106.15 and 114.56 seconds respectively.
Both peaked at 2,428.23 MiB allocated and 4,202 MiB reserved.
The archived control was reused. The 14th epoch's per-gap
loss was 0.00005461 for Unary and 0.00004495 for Joint. The two
objectives differ. These training losses cannot establish which
classifier handles new lines better.

The 168 batches of 32 lines per reader include file loading, gap
analysis, recording the decisions and recognizing the words for
all three methods. They exclude model loading and final prediction
file writes. Batch times are per group of 32 input lines. The p95
is the 160th sorted observation. Each process peaked at 353.83
MiB allocated and 1,994 MiB reserved.

| Reader | Timed s | Lines/s | Median ms | p95 ms | Container s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1217 | 39.26 | 136.93 | 230.17 | 252.47 | 49.37 |
| 1218 | 39.26 | 136.94 | 230.51 | 254.36 | 49.49 |
| 1219 | 39.06 | 137.63 | 229.59 | 253.62 | 49.29 |

A device sample during the first run showed 43,142 MiB free.
This single observation does not establish minimum headroom. After
the final container ended the card was idle with 45,458 MiB free.
No service, credentials, application traffic or new release was involved.

All three readers produced identical boundary evidence for the
three methods. There were no tied paths or zero margins. An
independent decoder checked 1,538,731 Joint spans, every measured
gap and 194,652 output regions over 48,384 rows. Separate scoring
matched 97,218 integer counts, 11 Boolean checks and 324 numerical
comparisons including all 108 paired intervals. The largest difference
was zero. See [reproduction steps](../finetune/printed_words/PARTITION89-RUN.md).

| Receipt | SHA-256 |
| --- | --- |
| Model lock | `d2314c6e0771438e9cfbe017bbbf197b5fbcb44af83a960a5d2552baae588311` |
| Independent training audit | `10a8b009e21fa03d3a57f3e6aff94323c3e8f680c43c95765463bdec18f2ee25` |
| Host 1217 | `18b645e7e743bf2cc5031f119aa3f3a9fc32cb0814b9d640872f9b538e0f6528` |
| Host 1218 | `8a7fdd7831c744dfc3b15d0538eeb2d41281de7dd96f4a9375dae6e0210fc5cb` |
| Host 1219 | `911c47d6b95fc9dca3de2351e3e1e5e2792759b1fed4a5a45b2542fac792a719` |
| Boundary evidence | `124b07cc5e681d42d335dee07cf616aee2eb82d3c2ef82a84bb84bd16e353bde` |
| Score | `7ba843e5e534db553324d0ab0123eaecfaff970ec0e178b20c487e1e676598a4` |
| Exact path audit | `0633329013a650961ad1672802739251c8e69b51768b4c390e4174932bd46289` |
| Independent outcome audit | `217377fb9eeb1ac0c8e66bb42f65d9d19aae952702528b43e994273ce3137737` |
