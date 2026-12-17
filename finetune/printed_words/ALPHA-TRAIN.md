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
