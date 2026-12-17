# Reproducing the printed amount captures

[Study 83](CAPTURES83.md) uses synthetic, prelocated amounts. The unit
for pairing is a source rectangle. Camera optics, page detection, rotation
and naturally occurring printing defects are outside this experiment.

## Source design

Each of the 192 single-value cells has three examples at each length
from seven through ten digits. Within a cell six of twelve amounts start
with zero. In the alternating cells each combination of initial script
and leading-zero flag occurs three times. Across the full alternating
set, each of those combinations occurs 48 times at each length.
Punctuation and the taka sign do not consume an alternating digit slot.
For grouped amounts, place the last three integral digits together,
then group the remaining digits in twos from the right.
Exactly two digits follow the period.

Each pair uses two bare amounts on a shared baseline, in the same face,
size, contrast and script pattern. Their lengths sum to 17. One starts
with zero. Alternating pairs use opposite initial scripts. The reference
factors describe the first amount. All eight style and value factors
are null on the 64 paper controls.

The generator checks the 98 opaque lists used by [study 78](PANEL78.md),
then reads its pinned summary and nine more lists. No old example or
prediction participates. Check each field and the concatenated digits
of each pair. Both the ASCII sequence and its zero-stripped form must
have SHA-256 first byte 128–239, the study 63 development band.
Check aliases through 24 digits, spelling variants, numeric families
and labels. Reject a pair together. There are 2,688 printed amounts,
2,880 distinct numeric families including unions and 47,328 padded
ASCII aliases. Historical lists differ in scope. Compare PNG and
dimensioned grayscale hashes where available. Compare binary source
ink before and after removing empty columns against study 78. These
checks do not exclude reuse of individual digit runs or measure overlap
with transformed model inputs.

## Captures

Use Pillow RAQM on contiguous runs from the paired Noto faces.
Bengali digits and the taka sign use Bengali fonts. ASCII digits and
punctuation use the Latin faces. Check font hashes and glyph support.
Subtract each word mask from lightly varied paper with a maximum
ink difference of 104 or 200. Apply a shared translation of up to
four pixels per axis. All ink boxes are integer, half-open and measured
on the uncompressed rectangle. The minimum observed outer margin was
20 pixels. The gap between two amounts was 26–38 pixels.

Encode qualities 78 and 48 independently from the same 512 × 80
grayscale image, then decode each and save lossless PNGs. No crop,
coordinate adjustment, foreground check or reader output influences
inclusion. JPEG behavior is specific to the recorded encoder and decoder.

## Private workstation replay

The dry run used Python 3.12.3, Pillow 10.2.0, libjpeg-turbo 2.1.5
and NumPy 2.5.5. Start with a new destination in the owner-only lab.
Verification regenerates every byte in memory without replacing files.

```sh
umask 077
LAB="$HOME/bengali-lab-1217"
OUT="$LAB/captures83-dev"
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest eval.test_print_captures83
python3 -B -m eval.print_captures83 "$LAB" "$OUT"
python3 -B -m eval.print_captures83 "$LAB" "$OUT" --verify
```

Only `inputs/` is blind. Its five-key manifest and the local labeled
manifest are sorted by PNG digest. Keep sources, the JPEG and pixel
hash ledger, labels, inventory lists and summary local. Use
`eval.print_captures83.load(root, pin)` with the externally recorded
summary digest. It returns a dictionary sorted by source group.
Each value contains `(zero_based_manifest_index, ref, blind_item)`
triples in `original`, `jpeg78`, `jpeg48` order.

| Aggregate | SHA-256 |
| --- | --- |
| 107 inventory pins | `acd06eb38075c7f467cce1baf9711ead7ce1021357b0c9384a608927d3e361e0` |
| `sources.jsonl` | `e7f0717ef698ae730b8babd8d80cd480c3cb67cecd7b16ed5fbce09e58b7c4c2` |
| `inputs/manifest.jsonl` | `b8a15ce51b4aec1fce4789d10b8c81c4a2770d5faf93769e097e0d454ade4a16` |
| `manifest.jsonl` | `281b949cc464fdc12d81efadef43fb1626150b1e809a42d33ec8a575cd6edb9d` |
| `summary.json` | `a27a556863cabe859745030236a773bbfe3c11c4beea616bd40b7975ab72a21c` |
