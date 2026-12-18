# One-letter supplement for printed code recognition

This is a **training-only** comparison. Can single-letter edits in
numbers help a printed recognizer distinguish letters embedded in codes?
The generator fits no model and supplies no development or test examples.
Use the final pair order for both arms. Hold all other training rows,
augmentation, random streams and training steps fixed within each seed.
A training comparison still needs separate development and evaluation.

## Fixed design before rendering

* Pair 12,288 invented numbers of length 7–11 with 12,288 distinct
  alphanumeric fields. One digit becomes exactly one ASCII letter. No
  punctuation, spaces, labels from other datasets or focus-letter lists.
  Use all 52 letters, 236 or 237 times each, and each length 2,457 or
  2,458 times. Keep a deterministic shuffled order.
* Cross all four pinned Noto Bengali faces, the [eight numeral
  sizes](NUMERAL-TRAIN.md), four scripts and three slot roles, 32 pairs
  per cell. Use digits in Bengali alone, ASCII alone, alternating scripts
  or two contiguous blocks of at least two characters. Balance both
  orientations within mixed cells. Replace the first digit, a uniformly
  selected interior digit or the last digit in 4,096 pairs apiece.
* Start 12 of 32 codes in every interior and final cell with a zero,
  on lengths 8–11 to leave room for distinct stripped values in the
  reserved hash band. Preserve exactly one leading zero on both digit
  sequences in these pairs. First-slot controls start nonzero. Replacing
  an initial zero would give both arms the same stripped numeric family.
  In eight non-leading pairs per cell require a repeated adjacent value
  outside the edited position. Other draws may also contain repeats.
* Draw one mask per glyph at natural advance on a shared baseline.
  Reserve enough width for either glyph at the edited slot. Fix every
  other glyph mask and origin, canvas, margins, ink and training paper
  across arms. Check source pixels outside the slot are identical.
  Independently measure each tight ink box and run the original
  [single-word extraction](ink.py). Resampling and contrast normalization
  may change other pixels in the normalized crop. The comparison includes
  these visual effects, any changed frame counts and a change in target
  frequency. It does not isolate a character prior.
* Require distinct PNGs, decoded grayscale rasters and normalized crops.
  Check each target fits the worst [training shrink](train_scratch.py).
  Require at least one step per target symbol and one additional step per
  identical adjacent pair after taking the ceiling of frames divided by
  1.12. Repeated numeric values across scripts can have different glyphs
  and CTC requirements.

## Exclusions

Read only the 30 pinned opaque lists via
[print_tracking_keys.guards](../../eval/print_tracking_keys.py).
The SHA-256 of the sorted compact JSON pin map is
`f6dce511eb44b690318cd3f79e93593e9c66f0f82c0a2b5d1986976374724f19`.
Never open prior manifests, references, images, model outputs or targets.

Convert each field's decimal characters in order to ASCII. The edited
field omits one character in this key. For each of the two resulting
values hash both its literal and zero-stripped form with SHA-256.
Require first byte **64 through 95 inclusive** for every key. This
separates the new codes from the tracking training band 0–63 and later
bands starting at 96. Exclude prior value keys and families. Reject
word and label collisions including case and script variants, plus
previously inventoried PNG hashes. Never reuse a value, stripped
family or full label across distinct fields. Exact exclusions are
limited to the opaque inventories available. They do not demonstrate
generalization to unseen typography.

## Output contract

Use Python 3.12.3, Pillow 10.2.0 with RAQM 0.10.1, FreeType 2.13.2,
GI HarfBuzz 8.3.0 and NumPy 2.5.5. Run on CPU from the repository
root, under a fresh owner-only directory outside Git.

```sh
umask 077
W=finetune/printed_words
L="$HOME/bengali-lab-1217"
python3 -B -m unittest discover -s "$W" -p test_alpha_train.py
python3 -B "$W/alpha_train.py" "$L/alpha54-train" --lab "$L"
```

`summary.json` contains `version` equal to `printed-alpha-1`, `count`
equal to 12288, the space-free recognizer `alphabet`, `order_sha256`,
aggregate counts, source pins and a flat `files` map from file names to
SHA-256 digests. Bind the summary itself by its separately published
digest. Load only the summary and eight C-order arrays on the training
machine. Prefix each file name below with `number.` or `alpha.`.
Row indices pair the fields.

| Suffix | Type | Shape |
| --- | --- | --- |
| word_images.npy | uint8 | (12288, 32, 256) |
| targets.npy | int32 | (12288, 24) |
| frames.npy | int64 | (12288,) |
| sizes.npy | int64 | (12288,) |

Use one-based character IDs with zero padding per
[numeral_batches](numeral_batches.py). Verify each file digest, shape
and type before loading with pickling disabled. The remaining files
stay on the workstation. `pairs.jsonl` is the private ordered ledger
binding both source rasters, normalized rows, numeric keys and drawing
metadata. Sorted LF-terminated digests in `values.sha256`,
`labels.sha256`, `families.sha256` and `images.sha256` support future
exclusions. Source PNGs are rendered in memory and discarded. No raw
data or arrays enter version control.

### Font preflight before rasterization

HarfBuzz reported no glyph for any of the 52 ASCII letters in any
of the four Noto Bengali files. Keep both kinds of digit in those files
as in the numeral training supplement. Use the corresponding explicit
Noto Latin file for the substituted letter alone. Match family, weight,
size and baseline. Fail if the font digest changes or any glyph is
missing. This pairing makes the treatment dependent on the chosen
font companions. The four face and weight conditions remain fixed.

| Letter face | SHA-256 |
| --- | --- |
| Noto Sans Regular | `89c3c497f618fdaa0b2d1e98fef93582f28c71debd2c4a8cdf41f190ced2909d` |
| Noto Sans Bold | `e83493c945848ecd4a9ad0f6d19164541a0d3e23a9c952304a00a46e00272ac5` |
| Noto Serif Regular | `9d7583b7dc9e812afd32a14280c5cac3160012efe50c8d08938f4fea266ff67f` |
| Noto Serif Bold | `0af0ff2be8f84910fb21ec5fe1b6b7395e3073250502a334baf6ca2f860c88fe` |

## Frozen training stage

The design was committed at `2575a8a` and the letter font preflight at
`39d566b`, both before rendering. Use the generator and imports from
`ddda07a` to reproduce the stage. The order digest hashes one lowercase
hex pair digest per line, including LF. Each pair digest hashes the
concatenated lowercase hex SHA-256 digests of the UTF-8 number label
and then its edited label. Inventory entries hash the exact NFC label,
the encoded PNG, each literal and stripped ASCII numeric sequence, or
the stripped sequence with a leading `#` for families.

A separate CPU pass rerendered every pair, checked the changed pixels
against the designated cell, independently reconstructed normalization,
frame counts and target strings, and verified the private file hashes.
All 24,576 labels, families, PNGs, source rasters and normalized crops
were distinct. The four inventories had no exact collisions with the
corresponding entries in the 30 pinned guard lists. The value inventory
includes 24,576 literal keys and 6,144 additional stripped keys.

| Training coverage | Number | Alpha |
| --- | ---: | ---: |
| Fields | 12,288 | 12,288 |
| Target characters | 110,589 | 110,589 |
| Leading zeros in the digit sequence | 3,072 | 3,072 |
| Adjacent equal values in the digit sequence | 8,089 | 7,582 |
| Natural resized width above 248 px | 1,172 | 585 |
| All 64 frames used | 1,442 | 814 |
| Minimum frames before augmentation | 35 | 27 |
| Minimum spare steps after maximum shrink | 23 | 16 |

The edited letter was uppercase in 6,146 fields. It replaced an ASCII
digit in 6,101 pairs and a Bengali digit in 6,187. The edit changes
the normalized frame count in 7,350 pairs. The standard preprocessing
compresses wide ink horizontally to 248 px. It keeps the complete
extent. Repeat counts omit the letter and can therefore join two
same-valued digits that were separated on paper.

| Private artifact | SHA-256 |
| --- | --- |
| Summary | `9f8c193be63246acc3a4c075ff0b93fdcf9ebb752d17bc7fae070d8b9a49e963` |
| Pair order | `77d5758493c6834da31b61a275feadf83ed7d2ab9a9924113348d79bc06eba60` |
| Pair ledger | `7135b582219ebe7fb5e2ddb9bd9349baea7bb95fc88e923b0abf926e8559b24a` |
| Values | `fae7a552dc13ce02da090080e89fa788bd1ea728258a837f56a05fc59c01c1c5` |
| Families | `28a8f02dd8a8977891eb118128b26c5796553934e0ca602c1f5331c4ef5e82c1` |
| Labels | `fd314c9048bc30177a7263f0c5e4af4b89bb8b9d3e5f78287716ab8f2b0cf8bb` |
| PNGs | `db5d7d1cc3311bccf72d19fe756c3fcd4fc3762f9825894a94039b8f3874d782` |
