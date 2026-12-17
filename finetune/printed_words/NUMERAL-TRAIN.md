# Matched numeral training supplement

This offline study asks whether mixed-script training helps a printed
word recognizer preserve both script and value. The [generator](numeral_train.py)
supplies two training arms. It performs no recognition, confidence fitting
or evaluation.

## Controlled contrast

Each arm contains **24,576** single-word grayscale images in the same
order. Each of 12,288 distinct digit sequences contributes two rows.
The homogeneous arm renders every sequence once with ASCII digits and
once with Bengali digits. The mixed arm changes a subset of positions,
then complements every digit's script on the second occurrence. Both
arms have exactly equal exposure to each digit in each script, including
within a given sequence, face and size.

* Generate 2,048 values each for leading zeros, repeated digits, adjacent
  digit pairs, calendar dates, decimal amounts and numeric references.
  Cover all 100 ordered digit pairs across a script transition in both
  directions. Repeated-value runs include two or three equal digits.
* Cross each role with four Noto Bengali faces (Sans and Serif, regular
  and bold), eight nominal sizes from 22 to 48 px and four mixed patterns.
  These change an isolated digit, a suffix, an interior block or alternate
  digits. There are 16 values per cell. The paired homogeneous row uses
  the same face even for ASCII digits.
* Keep punctuation, baseline, font origin, canvas dimensions, paper,
  ink level and row order matched across arms. Measure half-open boxes
  separately after compositing. Different glyphs can change ink widths,
  observed CTC frame counts and the number of identical adjacent output
  characters. The treatment varies script transitions and those visual
  consequences together.
* Check one detected region using the original [ink path](ink.py). Require
  enough CTC frames after the maximum 1.12 shrink factor for every label
  plus a blank between identical adjacent characters. Check uniqueness
  of encoded PNGs, decoded rasters and normalized word crops across arms.

## Exclusions

Hash the **entire** sequence of ASCII decimal values, preserving every
leading zero and stripping all punctuation and currency symbols. Accept
only values with first SHA-256 byte below 192. Reject prior value hashes
and check all four forms against the earlier word guard as full text,
with edge punctuation removed and as the digit string alone. Exclude
prior image hashes. Only sorted opaque hash lists enter from other
datasets. No other split is generated.

| Guard | Count | File SHA-256 |
| --- | ---: | --- |
| Prior digit sequences | 25,701 | `228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d` |
| Full word and stripped forms | 38,323 | `d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73` |
| Full PNG hashes | 35,968 | `5d1e14aa138aac9cd44d57ce8603e0a52eea1ef8ffeedc23c2a8f8f9ae5626be` |

## Reproduction

Use Python 3.12.3, Pillow 10.2.0, RAQM 0.10.1, FreeType 2.13.2, GI
HarfBuzz 8.3.0 and NumPy 2.5.5. Use fresh paths outside Git under an
owner-only directory. Run from the project root.

```sh
umask 077
python3 -B -m unittest discover -s finetune/printed_words -p test_numeral_train.py
S=finetune/printed_words/numeral_train.py
python3 -B "$S" "$SMOKE" --exclusions "$GUARDS" --prior-values "$PRIOR" --smoke
python3 -B "$S" "$FULL" --exclusions "$GUARDS" --prior-values "$PRIOR"
```

`GUARDS` contains `words.sha256` and `images.sha256`.
`PRIOR` is the prior value list. The smoke stage exercises 1,536 images
per arm and may overlap full training. Keep it out of evaluation.

Each arm has a `summary.json` and a `train/` directory with the original
[manifest fields](TRAINING.md), one measured box per label, sorted
`images.sha256` and `labels.sha256` and anonymous `inputs/`. Load the word
tensors as a recognition-only supplement. The original scratch loader
requires both train and development splits and positive gap labels.
Keep the cut head and its training examples separate.

The root summary binds both arm summaries, the sorted `values.sha256`
and the value order. Each list hashes one lowercase hexadecimal value
digest per line including LF. The order digest includes both occurrences
in their shuffled positions.

## Frozen generation

| Count per arm | Homogeneous | Mixed |
| --- | ---: | ---: |
| Distinct labels | 24,576 | 24,576 |
| Words using both digit scripts | 0 | 24,576 |
| Bengali digits | 102,520 | 102,520 |
| ASCII digits | 102,520 | 102,520 |
| Words with a leading zero | 5,900 | 5,900 |
| At least one repeated adjacent value | 16,216 | 16,216 |
| With punctuation or currency | 12,288 | 12,288 |
| Minimum spare frames under shrink | 14 | 14 |

Leading zeros and neighboring repeats count the sequence after removing
punctuation. Every face contributed 6,144 rows per arm and every size
3,072. The labels contain 4–14 code points. Independent reloading verified
all 49,152 images, tight ink boxes, pair order and distinct normalized
crops. Each of the 100 ordered digit pairs occurred across a change of
script at least 234 times in each direction in the mixed arm, counting
the digit sequence alone. No prior examples or predictions informed
the construction. This synthetic training contrast cannot establish
accuracy or calibration on real documents.

| Artifact | SHA-256 |
| --- | --- |
| Root summary | `f9c0b4196be0586c834fb901df287904c783d2523c64ab33b17c751092574cc0` |
| Sorted values | `ff691d956e9c83655c2ca4d3f22509b46146734f12487623a366e2578190a758` |
| Occurrence order | `dbec0eb341065a813dd7a29c88b76fc3556930d2518f5cde0d6e83dbf87fb78a` |
| Homogeneous summary | `fb391618ef397dea15bd2e94bab3acbb2373b3ab6b919ff1db68bedd615bd18d` |
| Homogeneous references | `9325b9527dee0059cabdbb29a6959a3d98a2f99a714dcc56f83bf2eb928e569c` |
| Homogeneous inputs | `adf75c5580c42449c37d7535bd009c718216c6520d851bfe4e8c052860ab0f22` |
| Mixed summary | `1121ba11b76c607bed4e22654a0defee670b9abd498dd4be38397a6dd0291875` |
| Mixed references | `4e1f4abd8b6c6b8a3531b0cb840ddc1e33d8f8b3f850f9396cf257657bdc78fb` |
| Mixed inputs | `f1f11fb5047c904bb55fbf6d0e3eb13d31e72014d429c75b2f0b25a60ab8f56d` |
