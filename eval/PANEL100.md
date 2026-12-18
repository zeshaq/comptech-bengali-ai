# Paired fields for the single-letter study

The [study protocol](../finetune/printed_words/LETTER100.md) freezes the
comparison. The [generator](print_panel100.py) draws new identities in
three disjoint partitions. Only the five-key image manifests and their
anonymous PNGs go to an observer. The source, group, rendering and
reference files stay private. No model is involved in constructing or
accepting a rendering.

## Assignment

Each single source supplies three observations per capture. The digits
and amount share a script sequence and leading zeroes. Replace one
character of the already spelled digits with one ASCII letter. All
other digits keep their script and their order. Reuse the same paper,
placement jitter and encoding for the three variants. Ordinary text
shaping and centering can change the total ink width and the position
of the unchanged characters.

| Source counts | Training | Cutoff fit | Development |
| --- | ---: | ---: | ---: |
| Single sources | 12,288 | 1,024 | 1,024 |
| First, last, interior substitutions | 4,096 each | 342, 341, 341 | 342, 341, 341 |
| Length 8, 10, 12 | 4,096 each | 341, 342, 341 | 341, 342, 341 |
| Each of 52 letters | 236–237 | 19–20 | 19–20 |
| Uppercase, lowercase | 6,144 each | 512 each | 512 each |
| Other sources | 0 | 0 | 960 |
| PNGs across all views | 36,864 | 6,144 | 8,064 |

The cutoff grid uses sizes 18, 22, 26 and 32 and contrasts 110 and
195. Each mixed script has equal numbers of ASCII and Bengali starts
within every cell. The development controls include 384 two-letter
codes, 128 pairs, 192 Bangla words, 192 English words and 64 blanks.
Use a whole source as the resampling unit, keeping both captures
together.

The single sources have `kind=single` and views `amount`, `digits` and
`letter`. The controls have identical kind and view. Length and
leading-zero metadata in the letter view describe the original digits.
The location of the single ASCII letter gives its slot. Reuse the
study 96 reference fields and add `center_x` only for training letter
views. The floating-point training target starts at the word's left
edge, subtracts the left trim of the scaled glyph union, adds the
rounded origin of the relevant font run and the advance through the
letter, then subtracts half the letter's own advance. It is an
approximation of the horizontal letter center for three-frame
supervision. No center coordinates appear in anonymous data.

## Exclusions

The generator reads 204 sorted lists of opaque hashes. Their canonical
name-to-digest map hashes to
`118764fcb4ef9868885c56dce35ed789b243f75aa75171f00b3b6147047d98f0`.
The earlier study 96 guard contributes 184 lists. Its training and
development panels contribute ten each. The 193 comparable inventories
had zero collisions. Eleven lists use a different crop detector and
their overlap remains unknown. This does not exclude all recurring
substrings, glyph shapes or templates.

Check the first hash byte of literal and zero-stripped decimal keys
and of ordinary word families. Use inclusive ranges 0–95, 96–127
and 128–159. Check both the original digits and the digits remaining
after the substitution, plus the concatenated number for pairs.
Within one source, colliding aliases are intentional when a removed
leading zero leaves the same decimal value. Reserve the union once.
Compare spelling, case and script variants, padded aliases through
24 digits, ink masks with and without blank columns, pixels, PNGs
and groups across sources. Rejection sampling is bounded at 1,000,000
proposals per group. The highest realized count was 124,217.

## Reproduction

Use Python 3.12.3, Pillow 10.2.0 and NumPy 2.5.5 with the original
[rendering environment](../finetune/printed_words/VERIFY96-RUN.md).
Use an owner-only lab holding the exclusion lists and a fresh private
destination outside Git. The second invocation checks each stored file
against a new rendering.

```sh
umask 077
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest eval.test_print_panel100
python3 -B eval/print_panel100.py "$L" "$DEST" --workers 4
python3 -B eval/print_panel100.py "$L" "$DEST" --workers 3 --verify
```

The Python entry point `make(lab, out, verify=False, workers=4)`
returns per-split digests and counts. Use `load(folder, summary_pin)`
to verify one split and read its digest-ordered references. During
training only the training references are available. Seal cutoff
scores before joining cutoff references. Freeze thresholds and all
development observations before joining development references.

| Split | Private summary SHA-256 | Anonymous manifest SHA-256 |
| --- | --- | --- |
| Training | `2c2a774a98a703b76669eeaf4845a9c619a0718e8ac5e34cec2ebfebd64aa930` | `276861635e8f8f759760e20e5cfacd5c98cac5ad8a1283a2d2fa642f306ea8be` |
| Cutoff fit | `02d87d229cb39a864bb7ec7281a7560f8e764b7c02ed59496e656e6418fde01a` | `c4d21b5e8fa5e119f90a5e92b368b1e8e7b16b4ed7dc0f74538ee1a913161c1d` |
| Development | `0e00a21f7049b67f06886c97f360052a8b201966e52ea99bd31932c82cad8b41` | `82f31ba2fe37f65c1fe93333ebcc4a2ab7f14c9e0cdbd0a71b3c13e072b21233` |
