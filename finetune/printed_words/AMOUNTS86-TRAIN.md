# Paired training inputs for printed amounts

This is the data recipe for the [amended study 86 protocol](AMOUNTS86.md).
The [CPU generator](amount86_train.py) draws new, synthetic training
sources. It has no recognizer, development images, prior transcripts or
selection based on reading quality. The only historical data it uses
are pinned exclusion lists and their receipts.

## Why the first construction stopped

The original recipe at `53d8b96` required a valid robust foreground
box in each arm. A bounded pilot kept the prescribed factors and
drew new paper, placement and digits on each attempt. It filled one
slot. In the second slot, 209 of 256 raw proposals failed the decimal
or spelling checks. None of the 47 eligible proposals produced four
located regions. The slot used 18 px Serif Bold, contrast 110, seven
alternating digits starting in Bengali with a leading zero, bare
decimal format and JPEG quality 52.

| Observed training view | IoU ≥ 0.50 out of 47 | Entire canvas out of 47 |
| --- | ---: | ---: |
| Clean digits | 3 | 38 |
| Clean amount | 3 | 38 |
| JPEG digits | 0 | 35 |
| JPEG amount | 0 | 34 |

These counts describe a blocked slot. They do not estimate average
performance. The draft produced no package or fitted weights. The
aggregate failure receipt has SHA-256
`d53e126ae8baea2ee3a93fd8625ca7462b07c0f0e34ee7dcdca2964a081b39eb`.
The pre-fit amendment uses the original ink estimator in all four
arms and their observations. Version 2 keeps the factor assignment
and draws fresh digits, placement and paper.

## Source and image pairing

The 512 cells cross paired Noto style, font size, contrast, digit
pattern and format. Each has three sources at each length 7–10 and
each zero-prefix setting. An initial zero is always followed by a
nonzero digit. Mixed patterns alternate or switch once after
`length // 2` digits. Within every mixed cell the two starting scripts
have equal counts at each compression setting. Each cell has twelve
clean assignments and six each at JPEG 52 and 82.

The first arm renders the digits alone. The second renders those
digits with a decimal point before the last two digits. Grouped
amounts also carry a taka prefix and commas in the integral part,
with three digits at the right and pairs to the left. Marks do not
advance the digit script. Both renderings use the same 512 × 80
paper, contrast, paired fonts and placement jitter. Each centers
the complete word. Font runs, coordinates, crop widths and frame
counts can change when marks are inserted.

The third and fourth arms respectively use the digit and amount
versions. They reuse the original pixels on the uncompressed half.
On the same remaining half each uses one grayscale JPEG encode from
its own clean rendering, decoded at original size. Each training
region comes from [Line.observe](ink.py) on the uncorrected image
with all cuts suppressed. Source ink boxes check location at
IoU ≥ 0.50. They never define the classifier crop. A missing, clipped,
unlocated, colliding or CTC-infeasible rendering invalidates the
entire source. The next draw keeps its assigned factors. Rejection
counts charge the first failed check per draw. Selection of valid
training regions limits what this construction says about detection.

Every arm has 12,288 rows. The [paired fit](ALPHA-FIT.md) uses one
version per row and the same 73,728 replay examples for 86,016 per
epoch. At batch 192 this gives 448 updates per epoch and 2,688
across six epochs. The reader starts from syllable-27. Cuts stay
frozen. The 9,177 original lexical words containing Latin letters
carry four times the weight of the other examples. All new sources
carry ordinary weight. The generator performs no fitting.

## Private reconstruction

Set `LAB` to the private inventory root and `OUT` to a fresh output
path under an owner-only parent outside Git. The workstation run
uses Python 3.12.3, NumPy 2.5.5, Pillow 10.2.0, RAQM 0.10.1,
FreeType 2.13.2, HarfBuzz 8.3.0 and libjpeg-turbo 2.1.5. Run these
commands from the repository root.

```sh
umask 077
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d=finetune/printed_words
python3 -B -m unittest discover -s "$d" -p test_amount86_train.py
python3 -B "$d/amount86_train.py" "$LAB" "$OUT"
PYTHONHASHSEED=8602 python3 -B "$d/amount86_train.py" "$LAB" "$OUT" --verify
```

The historical guard binds 116 lists, including nine from study
83. For both the literal and zero-stripped ASCII decimal values,
the first byte of SHA-256 must fall in the training range 0–111.
Checks cover zero padding up to 24 digits, numeric families,
spelling and script variants, and available PNG, pixel, ink and
normalized crop fingerprints. Historical coverage varies by inventory.
Check for overlap with the fresh development partition separately
before fitting.

Only `summary.json` and the sixteen arrays are intended for isolated
fitting. The names are `{arm}.{column}.npy`, with arms `digits`,
`marks`, `jpeg` and `joint`. All arrays are C-contiguous. The training
loader expects exactly those 17 files in its input directory.

| Column | dtype | Shape per row |
| --- | --- | --- |
| `word_images` | uint8 | 32 × 256 |
| `targets` | int32 | 24, one-based symbol IDs with zero padding |
| `sizes` | int64 | Scalar target length |
| `frames` | int64 | Scalar CTC frame count |

Keep `pairs.jsonl` and the eleven sorted digest inventories on the
workstation. The order hash covers one compact UTF-8 JSON object per
array row with keys `digits`, `group`, `marks`, `quality`, sorted
keys and a final LF on each row. Quality is null, 52 or 82. The
private ledger links the actual crop hashes, boxes and widths to that
order. The summary binds every file by SHA-256.

## Workstation dry run

The generator filled all 12,288 slots from 46,593 proposals. The
decimal or spelling guards rejected 34,305 before rendering. No slot
needed more than 40 draws of the allowed 256. None of the eligible
renderings failed a later check. The grouped, low-contrast condition
therefore contributed the full 3,072 sources.

| Format | Contrast | Proposals | Rejected before rendering | Accepted |
| --- | ---: | ---: | ---: | ---: |
| Bare | 110 | 11,738 | 8,666 | 3,072 |
| Bare | 195 | 11,828 | 8,756 | 3,072 |
| Grouped | 110 | 11,433 | 8,361 | 3,072 |
| Grouped | 195 | 11,594 | 8,522 | 3,072 |

An independent reconstruction of each proposal stream found that
every slot retained its first eligible draw. In the audit’s order of checks,
34,200 proposals fell outside the hash band, seven repeated a family
already used in this build, 89 matched a prior family, and nine
matched a prior numeric key or alias.

The 49,152 rows include 36,864 distinct crops and 24,576 distinct
target strings. Exactly 6,144 sources have an initial zero. The
inventory includes 12,288 numeric families, 18,432 distinct decimal
keys and 208,896 padded aliases. Each arm contains all 12,288 sources.

| Arm | Target characters | Natural width above 248 | Frame range | Minimum spare frames | Minimum box IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| digits | 104,448 | 543 | 35–64 | 23 | 0.823 |
| marks | 135,168 | 681 | 37–64 | 22 | 0.776 |
| jpeg | 104,448 | 551 | 35–64 | 23 | 0.785 |
| joint | 135,168 | 718 | 37–64 | 22 | 0.699 |

At height 28 the recognizer resizes natural widths above 248 to
248 pixels. Minimum spare frames use `ceil(frames / 1.12)` after
the strongest scheduled shrink, less the target length and one
step for each adjacent repeated symbol. The IoU compares the
detected extent with the ink rectangle of the clean source render.

| Change | Crop bytes changed | Extent changed | Resized width changed | More frames | Fewer frames | Net frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| digits → marks | 12,288 | 12,288 | 11,772 | 9,853 | 1,431 | +24,335 |
| jpeg → joint | 12,288 | 12,288 | 11,760 | 9,901 | 1,383 | +25,305 |
| digits → jpeg | 6,144 | 1,019 | 963 | 330 | 248 | +545 |
| marks → joint | 6,144 | 1,621 | 1,516 | 659 | 326 | +1,515 |

All comparisons include the 12,288 aligned sources. Both JPEG
treatments changed exactly the same 6,144 indices. Compression can
move the observed boundary even when the target is unchanged.
Among the 1,536 compressed sources with grouped amounts and contrast
110, frame counts changed for 438 amount crops and 143 digit crops.
Those amount crops account for 1,138 of the net 1,515 extra steps
in the joint arm relative to marks. The marks intervention changes
glyphs, spacing, target lengths and often the number of CTC steps.
Any subsequent effect measures this combination under the fixed
training schedule.

## Reproducibility checks

A separate CPU check decoded all four target arrays, reconstructed
the inventories and order from the ledger, checked the aligned
pixel digests and frame budgets, and verified the paired changes.
For one source per JPEG quality per cell, it used the frozen
study 83 renderer and independently recomputed the threshold,
extent, resize and padding. All 4,096 arm images reproduced the
recorded crop bytes. The training loader's array comparisons also
passed. A second process with `PYTHONHASHSEED=8602` regenerated and
verified all 29 files, including the summary. No weights were
loaded. These are training input checks only.

| Artifact | SHA-256 |
| --- | --- |
| Generator | `32dee05a6edf478389c380a9632618d9817b03d8b6686c08f613dc318047ba3a` |
| Factor and JPEG assignment | `0b784be808d57ff8b7d73f10738197718729d012fdd4c927850b5f784f854610` |
| Historical guard | `4830d327fc5b2d4209ab1719ec3df2ec96e2015d44e65540521f7c6479dbc147` |
| Paired order | `563cf2ca4b4624ee6d865d270f5b79bb19e42a7e907897f595f8d8d24dc271bf` |
| Private ledger | `2107ceca8165d8cc75f8003155d52737db4ded231fe257ec442e5f6664fc5bb3` |
| Summary | `b997862b2ddf320088bef396bec1c93a223db015fe967c0d23b38ce99a2796ee` |
| Build and replay stdout | `fc80211664fbb4e0faba83aecce2b5a1e0f8964f89841c971da7be5bfeafaf23` |
