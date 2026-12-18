# A letter detector stopped 164 false number suggestions and lost seven correct ones

**Keep the number check offline.** Two frozen readers offered numbers
on 200 of 2,048 one-letter codes. Local reduced that to 36, a drop
from **9.77% to 1.76%**. The paired reduction was **8.01 percentage
points** (95% interval **6.45 to 9.62**). Local still allowed two
more offers on two-letter codes. It suppressed two correct amounts
and five correct digit strings. Ten of the 23 [prespecified
checks](../finetune/printed_words/LETTER100.md) failed.

The offer is a separate reading of a supplied field. It can confirm
the original OCR or disagree with it. The new detectors can withhold
an offer. They cannot change the original reading, restore a refusal
or replace text. Numeric offers on codes always count as errors,
including when another reader returns exactly the same number.

## Study design

Each single source had three views. We rendered digits, a decimal
amount and a code with one digit replaced by one Latin letter.
Every other digit retained its value and script. The
[synthetic panel](../eval/PANEL100.md) used separate sources for
model fitting, threshold fitting and evaluation. The 1,024 evaluation
sources have an original and a JPEG quality 65 capture of each view.
Another 960 control sources bring the evaluation total to 8,064
images. The checks use whole 512 × 80 fields. Shaping and centering
can shift unchanged characters when a digit is replaced.

* **Unguarded** uses the [two existing checkers](VERIFY96.md).
  Both must accept the field and return identical, nonempty strings.
  They agreed on nonempty text on 651 one-letter code images.
  The eligibility test already withheld 451 of those agreements.
* **Local** is a new 51,961-parameter convolutional network. It
  searches for a letter at 128 horizontal positions and uses the
  highest logit. Only training received approximate letter centers.
* **Pooled** uses a fixed logistic classifier trained on 256 features
  from the two frozen readers. Local was the prespecified primary
  method. We applied the same cutoff rule separately to each method.

The original readers received no score or label from the new
detectors. We froze both fitted models before scoring the cutoff
panel. For each method the threshold was the maximum score on
all 4,096 legitimate number captures in that panel. Only a score
strictly above it can block an offer. There was one equality for
each method, retained in both cases. No development score tied.
We froze the development readings before joining their references.

| Cutoff fitting | Local | Pooled |
| --- | ---: | ---: |
| Threshold | 5.177087783813477 | 3.5170934164438625 |
| Vetoed one-letter codes / 2,048 | 1,981 | 1,811 |
| Nearest nonzero distance from cutoff | 0.06162 | 0.01911 |
| Nearest development distance | 0.00453 | 0.00656 |

## The false offers that remained

The primary interval uses 5,000 paired resamples of the 1,024
sources, keeping both captures together. Local stopped at least
one false offer on 98 sources. It stopped both on 66 of them.
The other 32 each lost one false offer. The last two columns count
positive detector decisions on **all** images whether or not an
offer was present.

| One-letter code | Images | Original offers | Left by Local | Left by Pooled | Local vetoes | Pooled vetoes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 2,048 | 200 | 36 | 126 | 1,950 | 1,803 |
| Original capture | 1,024 | 99 | 19 | 63 | 976 | 903 |
| JPEG 65 | 1,024 | 101 | 17 | 63 | 974 | 900 |
| First position | 684 | 77 | 11 | 50 | 652 | 584 |
| Interior position | 682 | 48 | 18 | 37 | 633 | 613 |
| Last position | 682 | 75 | 7 | 39 | 665 | 606 |
| Uppercase | 1,024 | 77 | 6 | 36 | 992 | 952 |
| Lowercase | 1,024 | 123 | 30 | 90 | 958 | 851 |
| Original digits ASCII | 512 | 43 | 4 | 20 | 489 | 462 |
| Original digits Bengali | 512 | 52 | 12 | 40 | 487 | 445 |
| Alternating scripts | 512 | 50 | 6 | 38 | 495 | 435 |
| Scripts in blocks | 512 | 55 | 14 | 28 | 479 | 461 |
| Eight characters | 682 | 82 | 13 | 45 | 649 | 611 |
| Ten characters | 684 | 74 | 11 | 48 | 648 | 582 |
| Twelve characters | 682 | 44 | 12 | 33 | 653 | 610 |
| Original starts with zero | 1,024 | 96 | 17 | 59 | 981 | 909 |
| Original starts with a nonzero digit | 1,024 | 104 | 19 | 67 | 969 | 894 |

Local fired on 95.21% of one-letter codes, yet it blocked only
82% of the false offers. The code detector and eligibility readers
missed some of the same images. Thirty of the 36 remaining cases
contained a lowercase letter. This is a descriptive breakdown on
the frozen panel. No letter or position received a new cutoff.

| Other control | Images | Original offers | Left by Local | Left by Pooled | Local vetoes | Pooled vetoes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-letter code | 768 | 2 | 2 | 2 | 761 | 764 |
| Two amounts | 256 | 0 | 0 | 0 | 0 | 0 |
| Bangla word | 384 | 0 | 0 | 0 | 380 | 384 |
| English word | 384 | 0 | 0 | 0 | 384 | 384 |
| Blank | 128 | 0 | 0 | 0 | 116 | 56 |

There were no offers to test on pairs, ordinary words or blanks.
A positive veto is not reliable evidence of a particular letter.
Local fired on 116 blanks. Both two-letter mistakes survived even
though the detectors fired on nearly all the other two-letter images.

## The cost on genuine numbers

| Field and capture | Images | Original correct offers | Local correct | Local vetoes | Pooled correct | Pooled vetoes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount, original | 1,024 | 975 | 974 | 2 | 974 | 2 |
| Amount, JPEG 65 | 1,024 | 971 | 970 | 3 | 970 | 2 |
| Digits, original | 1,024 | 988 | 985 | 3 | 974 | 25 |
| Digits, JPEG 65 | 1,024 | 974 | 972 | 2 | 962 | 28 |
| Total | 4,096 | 3,908 | 3,901 | 10 | 3,880 | 57 |

Local withheld seven correct offers. The three other vetoes were on
fields already refused. Both amount losses were grouped numbers
with leading zeroes and scripts in blocks. The five digit losses
were two ASCII strings, two with scripts in blocks and one alternating.
Pooled withheld 28 correct offers. All three methods retained the
same two incorrect grouped amount offers. All correct offers were
also correctly positioned under the original box comparison.

## Agreement with the original OCR

Marks and Joint here are the [study 86 readers](AMOUNTS86.md).
Each has three separately trained seeds. Each row counts the
same 2,048 captures three times. Confirmation requires both a
correct offer and an exact, located OCR word. A recovery is a
correct offer on a located, incorrect OCR reading. A challenge is
a different offer against a correctly read OCR word. Other includes
different wrong readings. A refusal cannot recover a mistake.

| OCR family and field | Method | Confirmed | Recoveries | Challenges | Other | Inconclusive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Marks amounts | Unguarded | 5,682 | 156 | 3 | 3 | 300 |
| Marks amounts | Local | 5,676 | 156 | 3 | 3 | 306 |
| Marks amounts | Pooled | 5,676 | 156 | 3 | 3 | 306 |
| Joint amounts | Unguarded | 5,759 | 79 | 6 | 0 | 300 |
| Joint amounts | Local | 5,753 | 79 | 6 | 0 | 306 |
| Joint amounts | Pooled | 5,753 | 79 | 6 | 0 | 306 |
| Marks digits | Unguarded | 5,755 | 131 | 0 | 0 | 258 |
| Marks digits | Local | 5,743 | 128 | 0 | 0 | 273 |
| Marks digits | Pooled | 5,680 | 128 | 0 | 0 | 336 |
| Joint digits | Unguarded | 5,843 | 43 | 0 | 0 | 258 |
| Joint digits | Local | 5,830 | 41 | 0 | 0 | 273 |
| Joint digits | Pooled | 5,765 | 43 | 0 | 0 | 336 |

For Marks amounts, Local corroborated 2,910 original and 2,766
compressed readings out of 3,072 each. Both cleared the half-coverage
requirement. Genuine numbers had no misplaced agreement, shared
wrong string, high-score shared mistake or unanimous wrong reading
in this comparison. Both classifiers still lost correct confirmations.
Local also lost three possible recoveries for Marks digits and two
for Joint digits, all on compressed captures.

Code fields show the risk of treating agreement as proof of eligibility.
The following counts measure exact text agreement with a spurious
offer on one-letter codes. Each OCR family made 6,144 attempts. The
last column counts agreements with an OCR score of at least 0.99.
There were no such agreements at any score on two-letter codes.

| OCR family | Method | Offers across three seeds | Equal wrong texts | High-score agreements |
| --- | --- | ---: | ---: | ---: |
| Marks | Unguarded | 600 | 101 | 64 |
| Marks | Local | 108 | 30 | 20 |
| Marks | Pooled | 378 | 70 | 47 |
| Joint | Unguarded | 600 | 99 | 62 |
| Joint | Local | 108 | 30 | 21 |
| Joint | Pooled | 378 | 70 | 46 |

Each of the six OCR readers agreed with ten surviving one-letter
offers. In a [separate replay](../eval/print_letter100_agreement.py)
we required agreement on the exact same image. On **six images from
three sources**, all six OCR readers scored the wrong numeric offer
at 0.99 or higher. Both the original and compressed capture of
each code failed. These readers share training and architecture.

| One-letter offers | Images / sources | At least one high agreement | All six high |
| --- | ---: | ---: | ---: |
| Unguarded | 200 / 115 | 27 / 15 | 19 / 10 |
| Local | 36 / 20 | 10 / 5 | 6 / 3 |
| Pooled | 126 / 73 | 20 / 12 | 14 / 8 |

Each cell counts images and distinct sources. This descriptive check
did not change either cutoff or the decision.
A code or account value still needs evidence of what the
field means and a review path for uncertain text. Keep the original
reading and any alternative separate. This trial tested centered
synthetic fields, with no real documents, service or application
traffic.

## Runtime and verification

Both methods used four CPU threads on 36,864 training images. Local
ran all 6,912 scheduled updates in twelve epochs. All 51,961
trainable parameters changed. Twelve updates clipped the gradient
norm. Pooled used the archived readers without changing them.
The independent run reproduced all 36,864 × 256 features exactly.
The logistic fit reported convergence without warning after 718
iterations. Its recomputed maximum absolute gradient was
3.96 × 10⁻⁸, above the requested 10⁻⁸ tolerance. We did not
repeat or tune the fit.

| Method and split | Elapsed s | CPU s | Peak RSS MiB | Median batch ms | p95 batch ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local training | 1,291.17 | 4,765.18 | 2,191.77 | — | — |
| Pooled training | 53.47 | 175.28 | 2,308.32 | 69.82 | 89.78 |
| Local cutoff | 4.72 | 17.01 | 713.18 | 40.88 | 52.60 |
| Pooled cutoff | 7.96 | 29.70 | 886.85 | 73.26 | 88.82 |
| Local development | 5.78 | 20.59 | 781.94 | 36.92 | 45.51 |
| Pooled development | 10.77 | 40.21 | 961.05 | 76.84 | 89.71 |

The p95 column uses nearest rank. Batches of 64 measure Local inference
or the two frozen readers' feature extraction for Pooled. Pooled
also took 9.49 seconds to fit the regression, 0.008 seconds to score
the cutoff features and 0.016 seconds for development features.
Elapsed times include the main checks and file handling, excluding
interpreter startup and preparation of normalized input arrays.
Processes ran on separate cores with other work in progress. The
original offer pair took 9.61 timed seconds on development. The
six individual OCR runs took 39.86–46.44 timed seconds apiece.

The [reproduction instructions](../finetune/printed_words/LETTER100-RUN.md)
include all process launch checks. Both image preparation programs
produced identical development bytes. A separate implementation
reproduced all 28,416 scores byte for byte. Recomputing the linear
scores at higher precision changed no decisions. A second audit
froze its independent outcomes before reading the main report.
It found zero differences in 24,800 values including the
paired result, all 23 checks and the six readers' outcomes.

| Evidence | SHA-256 |
| --- | --- |
| New models | `e2baafbe1b59548d71d1c1f841163b3e655701a146130c266c02554441d15d28` |
| Cutoff readings | `a104b623a8511489d28961478d8063e1c9ac5de844c5272f735887427877e0ca` |
| Cutoffs | `8314b5859f337a734f3ecb2910c1c6587494a8a5870cb9120111af213fef2d3d` |
| Development detector scores | `c7fc5e419551aa31ee50bc74061f03e3a31a1c2494464b64d028abb0a75d9407` |
| Observation index | `956adb91b7a97cf763ae02436785f5d96125df9a0c6ae2bc82c1498e59eb7b60` |
| Aggregate score | `aaffcb4a86a36e4dde5e25a415e65561c419a44d259b5f167961e25e1dc7ccf3` |
| Independent model audit inventory | `814bb8a3bab3d4db95ab861dfc7a6a2ae3251d1c097bbb80bdbd2fc2816a902c` |
| Independent outcome audit | `6ea059d3522f7e72479a1df8bfb29b888319501395ec62e2e5fa2ed073a5443b` |
| Comparison | `5f2f18492c7c9882124c6e94d5baeb3dba033511541cd51433d95cb9d63bb9d3` |
| Same-image agreement replay | `922632bdd854fa64b98b7a26b4e3b1105079cb1b585e47e386b58f794ffca0e6` |
| Separate one-letter intersection check | `324ca2ce8aa4dc3e0474294aaeca59263b7bc3da6279b95e42924d15352fe9db` |
