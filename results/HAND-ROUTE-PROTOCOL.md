# Which crops belong in the handwritten digit reader?

The [development panel](../eval/hand_route_set.py) compares a handwritten
Bengali number with one unrelated input on matched paper. The routing
target is a prelocated field containing only handwritten Bengali digits.
Keep the original numeral sequence for recognition checks. All controls
have an empty target, even when they show legible numerals.

## Composition

Each of 41 development sheets supplies 14 groups. Each group pairs a
positive and a control under three views, giving **3,444 crops** with
1,722 positives and 1,722 controls. Each control occurs in two groups
per sheet and contributes 246 crops.

| Control | Construction |
| --- | --- |
| `hand_letters` | Random isolated Bengali letter masks from the same sheet |
| `ascii_digits` | Printed ASCII digits with the same ordered values and leading zeros |
| `latin_letters` | Random printed Latin letters |
| `printed_bn` | Random printed Bengali letters |
| `marks` | A horizontal rule, vertical bar, square or cross |
| `blank` | The exact paper before adding ink |
| `mixed` | One same-sheet handwritten letter replaces one digit at the beginning, middle or end. Other slots stay fixed |

The 574 distinct sheet and number combinations include 82, 99, 98, 98,
99 and 98 groups at lengths one through six. Of these, 152 begin with
zero and contain at least two digits, 277 have adjacent equal digits and
53 meet both conditions. All triples contain a repeated digit. That
keeps them distinct from the earlier [short-field triples](BPS-FIELDS.md)
and limits what we can infer about ordinary three-digit numbers.

Both members of each view share the exact integer paper raster, anchor,
nominal contrast and slot geometry. The normal and faint views use the
same masks and placement. Maximum ink darkening is drawn from 136–186
gray levels for normal and small, 27–57 for faint. Independent paper
noise across views prevents duplicate blank crops. The small view
reduces the mask height. Area resampling preserves glyph proportions.
Stroke coverage, spacing and perceived contrast can still vary. Crops
span 113–650 pixels in width and 82–122 in height.

## Provenance and limits

Md Monir Ahammod Bin Atique published
[BPS2025 v3](https://data.mendeley.com/datasets/mt6jfkxprj/3) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep this
attribution and the following changes with the private derivatives.
Use only the development sheets ending in 1 from the
[verified project split](BPS-GLYPH-AUDIT.md), pooled across the three
original directories. The [digit inventory](../eval/bps_fields.py)
yields 378 single-component masks. Letter directories 0–42 contain
1,764 raw files for 1,763 sheet and class keys. Omit the duplicated key.
Use the [same ink extractor](../finetune/v2/build_bps_lines.py) and keep
single-component letter masks with both dimensions at least 20, aspect
ratio 0.4–1.6 and ink fraction 0.09–0.65. This leaves 1,161 available
masks. They are resized and composited, without transcribing words or
retaining source identifiers in the panel.

Each printed control uses both bundled typefaces equally. See the
[font register](../eval/fonts/FONT-LICENCES.md),
[Hind Siliguri notice](../eval/fonts/licenses/HindSiliguri-OFL.txt)
(Indian Type Foundry, SIL OFL 1.1) and
[Kalpurush notice](../eval/fonts/licenses/Kalpurush-OFL.txt)
(Tanbin Islam Siyam, OFL 1.0 in the font and 1.1 in the repository).
Render isolated characters at 108 px with RAQM before fitting the masks.

This is a development diagnostic. Sheets and masks recur across groups
and prior development exercises. The same source mask can repeat within
a number. Score each crop independently, keep the six related images
together and account for dependence at the sheet level. The sheet tag
only approximates authorship. Report each control kind and view as well
as overall retention and false acceptance. Balanced synthetic prevalence,
font coverage and isolated mask assembly limit conclusions about new
writers, naturally joined strokes, real paper or deployment traffic.

## Private reconstruction

Use Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.5, Pillow 10.2.0, FreeType
2.13.2 and RAQM 0.10.1. Set `DATA` to the parent of `BPS2025` and
`DEST` to a fresh directory under an owner-only parent outside Git.
Skip preparation for an existing stage.

```sh
umask 077
python3 -B -m unittest discover -s eval -p test_hand_route_set.py
python3 -B eval/hand_route_set.py "$DEST" --prepare "$DATA"
python3 -B eval/hand_route_set.py "$DEST" --verify "$DATA"
```

Only `inputs/` contains blind material. Its `manifest.jsonl` is sorted by
PNG SHA-256. Fields are `id`, `img`, `image_sha256`, `width`, `height`.
Both hashes equal the PNG digest. The filename appends `.png`.
The separate local `manifest.jsonl` adds opaque `group` and `sheet`,
`kind` (`digits` or a control), `view` (`normal`, `faint`, `small`) and
`label`. Keep this file on the scoring machine. `load(root)` checks both
manifests, image inventory, hashes and grayscale headers. It returns the
aligned inputs and references. No predictions or threshold choices enter
construction.

| Artifact | SHA-256 |
| --- | --- |
| Ordered development digit source inventory | `328e437f312bb4f6579e620d99fe3187c554dbbc1376f91ef724597869807610` |
| Ordered development letter source inventory | `10293fc54fdda384678b522cfba5b872cd67540e491b1b9466060914d7b654be` |
| `eval/bps_fields.py` | `6d7bf7c863bed0804e029f7dac594179e4874d179d526e7526d8232d0c5eb8e6` |
| `finetune/bps_integrity.py` | `7451857de0562b8d4d5fa5d700c120aed5bd503b78550d68143bde2d6bb82853` |
| `finetune/v2/build_bps_lines.py` | `24f84a4a5f06316812ee315567c3d5aa741ae033c420a4b68bb36ad354c876f5` |
| `HindSiliguri-Regular.ttf` | `45071a7da902a74877f432722f525d00502d61aef71fca4cab3da8a23156c33d` |
| `Kalpurush.ttf` | `83613a03e53aad8337f2be9fb974409a23c1d99b3b4b494567ba9d156c492b01` |
| `eval/hand_route_set.py` | `13f15078e5805a9ce3dce8a88e05408ab4ff54b0bdb65b58643003adf32f7faa` |
| `inputs/manifest.jsonl` | `1b1b5b43520551a72e45f41fd66de34310c20679f2ecd26ef1936008b84eab0e` |
| Local `manifest.jsonl` | `ac343efd00b5e0a854f4b19dc85ac879fb1d7745840e6aa37c2405f819e17f41` |

Five synthetic tests passed. Full reconstruction matched both pins.
A separate Pillow readback found 3,444 distinct decoded 8-bit grayscale
rasters without embedded metadata, correct pair sizes and matching
outer margins. These checks cover the fixture only.
