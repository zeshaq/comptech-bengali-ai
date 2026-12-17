# Private printed lines for confidence estimation

`printed-confidence-1` supplies two disjoint pools of invented printed
fields. Use **fit** for fitting correctness estimates on the outputs of a
frozen recognizer. Keep **validation** sealed until the recognizer, score
model, features, decision rules and evaluation code are fixed. Never train
the recognizer or select a checkpoint on either pool. This generator
performs no inference.

## Sampling unit

| Inventory per pool | Count |
| --- | ---: |
| Clean and stressed image pairs | 2,048 |
| Images | 4,096 |
| Blank controls | 512 |
| Images per nonzero word count from 1 through 7 | 512 |
| Distinct positive labels | 1,792 |
| Unique word families | 7,168 |
| Word boxes including both views | 14,336 |
| Positive images per face | 896 |
| Stress images per stress kind including blank controls | 512 |

Each group has two views with the same tokens, font face and nominal type
size. Both remain in the same pool. The SHA-256 group ID is derived from
the version, pool, word count and prespecified index before any rendering.
Resample whole groups when computing uncertainty, including all their
words and both views. Preserve the pairing when reporting changes between
clean and stressed readings. Report blank controls separately. Do not
interpret the balanced synthetic prevalence as real document prevalence.

The [word generator](confidence_words.py) combines original Bengali and
English fragments, numbers, dates, amounts and codes into invented fields.
The fragments are typographic exercises. Accidental real words are possible.
Half the multiword groups change language partway through. The scripts
include Bengali and ASCII digits with leading zeros, punctuation and
Bengali conjuncts. Every label is NFC and fits the existing 146-symbol
alphabet.

A fixed hash assigns every constituent spelling to one pool, even when
used in both component positions. A lexical family ignores case and
outside punctuation. Numeric families compare the sequence of digit
values after stripping leading zeros and ignoring grouping, separators
and script. That conservative key is used only to prevent reuse. Scoring
must preserve all characters, scripts, separators and leading zeros.
Neither family type recurs outside its own pair. Component fragments may
repeat within a pool. Fonts and paper profiles intentionally occur in both.

## Appearance and geometry

The [renderer](confidence_render.py) uses Noto Sans and Serif regular and
bold, with paired Bengali and Latin fonts. It samples eight sizes from
22 to 46 px, stepping down together to fit both views within 1,440 × 180.
Clean lines have strong contrast, flat or gently shaded paper and gaps of
0.26–0.55 times type size. Stress views use gray paper noise and can
include folds, dust or a rule near the edge. The same paper process
applies to positive and blank surfaces.

| Stress kind | Main change |
| --- | --- |
| `tight` | Gaps of 0.05–0.17 times type size and mild softening |
| `faded` | Ink intensity 112–160 on an 8-bit gray scale and mild softening |
| `blur` | Gaussian blur radius 0.61–0.82 px |
| `skew` | Upward or downward vertical shear corresponding to 0.8–1.75 degrees |

These are combined stresses. Spacing has no effect on a single word,
and a blank has only the paper treatment. The stress tag on each clean
view identifies its paired comparison. Neither stress tags nor reference
metadata should be used as model features.

Each word is shaped with RAQM on the shared baseline. The renderer applies
any shear and blur to its individual padded mask and measures a tight
half-open ink rectangle on the composited raster. Reconstructing the
unmarked paper must recover all four edges of every word box and leave
no unassigned changed pixels. Every word needs at least 48 gray levels
of peak difference. Antialiased boundaries count. Background rules and
dust are paper features. This is a visibility check, with no guarantee
that every synthetic word will be easy to read.

## Guard inputs

The source pins all five inputs. The original exclusions cover training
and development surfaces, bare words and PNG hashes. The supplemental
training manifest adds its surfaces, bare words and image hashes. The
independent evidence guard uses only its two opaque hash lists, for exact
full positive lines and exact PNG bytes. No images or labels from the
independent evidence set are needed. This last guard establishes no claim
of word-level or near-duplicate exclusion against that set.

| Guard | SHA-256 |
| --- | --- |
| Original `words.sha256` | `d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73` |
| Original `images.sha256` | `5d1e14aa138aac9cd44d57ce8603e0a52eea1ef8ffeedc23c2a8f8f9ae5626be` |
| Supplemental `train/manifest.jsonl` | `8529214af7c2d6b7cbdb9cab72e5b3ea7b4cad9a8c4f757eab8f8a624df6cea0` |
| Opaque `labels.sha256` | `9c782b308f350a78e8a81b069ae8f7ef4513cfb34b6faf12528f00b52b86801f` |
| Opaque `images.sha256` | `2462d61ddbcabc33e232e72e430a496212bc922e1cfc016e9eb74ee7f7a3d8dd` |

## Reproduce locally

Use Python 3.12.3, Pillow 10.2.0, FreeType 2.13.2, RAQM 0.10.1, GI
HarfBuzz 8.3.0 and the eight pinned TTF files. Set `OUTPUT` to a fresh
directory outside Git, `EXCLUSIONS` and `OPAQUE` to their digest directories
and `SUPPLEMENT` to the additional training manifest. Run offline from the
repository root.

```sh
umask 077
python3 -B -m unittest discover -s finetune/printed_words -p test_confidence_render.py
python3 -B finetune/printed_words/confidence_render.py "$OUTPUT" \
  --exclusions "$EXCLUSIONS" --supplement "$SUPPLEMENT" --opaque "$OPAQUE"
```

Keep the entire stage private. `summary.json` is written last and pins
the source files, fonts, guard files and both pairs of manifests. Each pool
contains a reference `manifest.jsonl` and sorted `images.sha256` and
`labels.sha256` lists. Only the relevant `inputs/` directory should be
visible to the recognizer. It contains grayscale PNGs named by digest and
a shuffled blind manifest with just `id`, `img`, `image_sha256`, `width` and
`height`. The reference manifest has the identical order and adds
`blank`, `label`, `words` with `text` and `box`, `group`, `condition`,
`stress_kind`, `face`, `size`, `paper` and, for positives,
`skew_mdeg`, `blur_milli_px` and `ink`.

## Frozen inventory

The file audit checked 8,192 distinct decoded grayscale rasters, 4,096
distinct group IDs, 14,336 distinct word families, 28,672 ink rectangles,
all manifest identities, exclusions and owner-only permissions. All 146
alphabet symbols occur in each pool. Images measured at most 1,440 × 117.
The minimum peak foreground difference was 63 gray levels in fit and 62
in validation. These checks establish corpus integrity only.

| File | SHA-256 |
| --- | --- |
| `summary.json` | `abe4ea8581040e98bcbd52837bca6fbc603449270da7572da00e7bd08b49c88f` |
| `fit/manifest.jsonl` | `c251bc088bfccb8a53ddcad0c89f70b290bef295b4912ca306c95e78f3cf01e4` |
| `fit/inputs/manifest.jsonl` | `bccc9137b7831ad165e00cc097d33963b1840fbecaa4d343b6955633271f2901` |
| `validation/manifest.jsonl` | `0d8e946d7007c0a3b263fe396b1524a34e8066f3216d73d6d484b06f7aa7de23` |
| `validation/inputs/manifest.jsonl` | `97aa477bffa295de9d0a917b45385b77983b2af386c8bc6cf94bef9fd5e4ce0d` |
