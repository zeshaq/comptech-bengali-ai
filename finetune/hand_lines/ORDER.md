# Reversible left-vowel order for CTC

This paired training experiment asks whether putting a left-sided
Bengali vowel closer to its visual position helps CTC alignment.
Use the [frozen internal split](DATA.md), identical images, architecture,
initialization, data order and training budget in each arm. Neither
this permutation nor its audit establishes a recognition gain.

## Alphabet and call order

Both heads have 165 outputs. Blank ID 0 also pads training targets.
IDs 1–161 are the existing fit-only NFC code points. The remaining
IDs are alternatives for three single vowel signs.

| Original code point | Reserved output ID | Fit moves |
| --- | ---: | ---: |
| U+09BF | 162 | 22,345 |
| U+09C7 | 163 | 35,674 |
| U+09C8 | 164 | 374 |

Only the numerical constants in `order.py` and the existing anonymous
fit arrays are needed for training. Keep the vocabulary, checks and
reference material local. The transformation takes ordinary Python
integer IDs without padding and never consults an image or a lexicon.

1. Slice each training row to its true length. Keep the control row
   unchanged. For the alternative call `order.encode(ids)` and then pad
   again. No lengths or bucket assignments change.
2. At inference first collapse adjacent repeats on the predicted CTC
   path, then remove blanks. Preserve repeats that had an intervening
   blank. Call `order.logical(ids)` for the control or `order.decode(ids)`
   for the alternative. Both return a new list of logical IDs and a
   malformed marker count. An all-blank path yields `([], 0)`.
3. Report both the number of malformed markers and the number of
   affected lines. Convert the returned IDs to text with the original
   workstation vocabulary. Keep every row and the original collapsed
   predictions. No second collapse, normalization or text repair
   is part of the permutation.

## Invertibility

A base is a Bengali consonant followed by at most one nukta. Use the
longest sequence of bases joined by one virama between consecutive
bases. Spaces, join controls and other characters end the sequence.
Use the consonant set checked in `test_order.py` against the pinned
vocabulary. Do not decompose multi-part vowels.

When a sequence is immediately followed by one of the three signs,
replace that sign with its own marker and move it before the sequence.
Skip this operation if the next character after the sign is a nukta
or virama. Removing the sign there could extend the sequence on the
right. Preserve every other symbol literally.

The input alphabet excludes markers, so only moved signs introduce
them. The consonant sequence is copied intact. The right-end guard
ensures that removing the sign cannot attach a further nukta or
joined base. Later moves can introduce only markers at that boundary.
A marker also cannot split a base plus virama from another base,
since the encoder takes a maximal sequence. Each marker therefore
identifies exactly one recoverable following sequence. Copy that
sequence and append the original sign. Applying this inverse to each
disjoint move recovers the complete input, even for unusual spellings.

On a predicted marker with no following base, an ambiguous end or a
split join, retain the corresponding literal sign in its observed
position and increment the malformed count. The control treats every
marker this way. Ordinary literal signs are always untouched. These
checks address marker syntax only. Linguistic validity is independent.

## Fit-only checks

The audit verifies the fit vocabulary, lengths and target digests.
All 11,234 rows round-tripped exactly. Of 58,394 relevant signs, one
stayed literal at an ambiguous boundary. The permutation changed
130,994 of 474,874 positions on 11,036 rows, counting positions whose
IDs differ. Tests also enumerate all 55,987 sequences of length zero
through six over a six-symbol representative alphabet.

CTC minimum length equals label count plus the number of identical
adjacent label pairs. The sum increased from 475,876 to 476,624 steps.
The minimum increased on 867 rows, decreased on 161 and stayed the same
on 10,206. Both arms have a maximum requirement of 121 and at least
49 spare frames using all steps in the assigned width bucket.

```sh
D=finetune/hand_lines
python3 -B -m unittest discover -s "$D" -p 'test_order.py'
python3 -B "$D/test_order.py" --audit "$STAGE"
```

The optional audit uses local NumPy and reads no images, index,
diagnostic targets or predictions. In ascending bucket and fit-array
slot order, append the byte length and encoded IDs as one byte each.
The aggregate SHA-256 of that stream is
`853e50d10841d2d35c083e070b66c8742d7dd50228deba0cf0f84d21261a80ad`.
