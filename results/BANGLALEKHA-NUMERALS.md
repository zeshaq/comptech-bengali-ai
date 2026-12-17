# Handwritten Bengali numeral transfer, 17 December 2026

The frozen BPS specialist read **366 of 400 isolated digits** and **318 of
400 four-digit composites** exactly in Bengali. Stock handwriting v1 read
0 and 6 exactly. Much of the difference comes from digit script. Even when
accepting ASCII digits of the same value, the specialist gained 59 singles
and 37 composites over v1. **82 composites still failed**, including six of
the 40 starting with zero. Keep these models offline and verify critical
readings against the image.

## Results

All four models saw the same 400 forms per length. The two lengths use
disjoint forms. Exact means the entire Bengali string
matches after removing outer whitespace. Counts were identical with raw
text. The mapped diagnostic replaces only ASCII digits with their Bengali
counterparts. It preserves leading zeroes, order, punctuation and spacing.
The wrong digits column counts numeric strings that fail after mapping.
Other includes nonempty readings with any character outside those two digit sets. Mapped
matches, wrong digits, other and empty partition each row. No run hit the
256-token cap.

| Input | Model | Exact | Mapped | Wrong digits | Other | Empty | Character edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | v1 | 0 | 307 | 22 | 71 | 0 | 403 |
| Single | BPS specialist | 366 | 366 | 22 | 12 | 0 | 35 |
| Single | Mixed | 361 | 365 | 18 | 16 | 1 | 41 |
| Single | Printed base | 2 | 305 | 30 | 65 | 0 | 408 |
| Four digits | v1 | 6 | 281 | 89 | 30 | 0 | 1640 |
| Four digits | BPS specialist | 318 | 318 | 41 | 41 | 0 | 104 |
| Four digits | Mixed | 304 | 304 | 45 | 51 | 0 | 123 |
| Four digits | Printed base | 68 | 215 | 139 | 46 | 0 | 1277 |

Character edits sum whole-string Levenshtein distances before mapping.
There are 400 and 1,600 reference characters. Insertions can push the
error count above the denominator. Of the 40 composites with a leading
zero, exact counts for v1, specialist, mixed and base were 0, 34, 32 and 5.
Mapped counts were 25, 34, 32 and 23.

The paired comparison below is for mapped matches against v1. Gains and
losses count forms on which exactly one of the two models succeeded.
Changes are in percentage points. Descriptive 95% percentile intervals
use 2,000 paired resamples of forms within each length, seed 1217.

| Input | Model | Gains | Losses | Change | 95% interval |
| --- | --- | ---: | ---: | ---: | --- |
| Single | BPS specialist | 67 | 8 | +14.75 | +11.00 to +18.75 |
| Single | Mixed | 64 | 6 | +14.50 | +11.00 to +18.50 |
| Four digits | BPS specialist | 66 | 29 | +9.25 | +4.50 to +13.75 |
| Four digits | Mixed | 60 | 37 | +5.75 | +0.75 to +10.75 |

## Data and limits

Nabeel Mohammed, Sifat Momen, Anowarul Abedin, Mithun Biswas, Rafiqul Islam,
Gautam Shom and Md. Shopon published [BanglaLekha-Isolated v2](https://doi.org/10.17632/hf6sf8zrkc.2)
on Mendeley Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [dataset file record](https://data.mendeley.com/datasets/hf6sf8zrkc/2/files/ffe73a3a-5999-4ad2-970f-3e14c141cdb1)
lists the archive checksum. This trial pinned the extracted numeral files
directly. The archive itself was unavailable for a byte comparison.

[Biswas et al., Table 1 and Figure 2](https://arxiv.org/pdf/1703.10661#page=3)
show 50 basic characters followed by ০১২৩৪৫৬৭৮৯ in row order. This maps
folders 51 through 60 to digits zero through nine. The local files had
19,748 matching class suffixes and a visual check agreed for every class.
Only the ten numeral folders and the naming guide were read. A form prefix
serves as a writer proxy in memory. No demographic fields or spreadsheet
data were exported or scored.

* 1,888 of 1,988 forms contained all ten digits. Excluding every form with
  a duplicate glyph by decoded dimensions and pixels left 1,875 complete
  forms. The pinned inventory hashes each form's ordered class bytes and
  file SHA-256 values, then hashes the sorted form digests. Its SHA-256 is
  `673727ced303058326b15a665fc6628556f1e1884830cfa35500a56b737dff12`.
* In that hash order the first 400 forms supply one digit each. The next
  400 each supply a different four-digit string. Every digit appears 40
  times at each position. Distinct offsets modulo ten prevent repeated
  glyphs in a composite. Reference generation uses seed 1217.
* We inverted the public white-on-black glyphs, scaled them proportionally
  into 64-pixel squares and placed them on white with 72-pixel center
  spacing. The resulting PNGs measure 96 × 96 or 312 × 96 pixels. The
  GPU received only anonymous PNGs and a manifest of opaque IDs, filenames
  and hashes. References were regenerated locally. The manifest SHA-256 is
  `461ce1ba48f4993023459f38eed22dd59d52f6e021bd297f653792ef32ea9822`.
* Independent pixel checks found 2,000 distinct source glyphs and 800
  distinct outputs. Neither set shared an exact RGB image and dimensions
  with the 6,263 staged adapter training and development items. Upstream
  pretraining overlap and writer identity across datasets are unknown.
  This trial used no training, prompt tuning or Reader holdouts.

These uniformly spaced composites omit repeated digits, touching strokes
and page context. The results do not establish accuracy on handwritten
amounts, dates, identifiers or complete forms.

## Runtime and reproduction

The [frozen probe](../eval/banglalekha.py) at
`88b8040f5e319d2f10c02caf02a83c56e1dacb23` checks both model revisions and
the exact [adapter](../finetune/ocr_adapter/README.md) digests. Both adapters
start from v1. The specialist trained on BPS2025 alone. Mixed added BN-HTRd
rehearsal, blank controls and additional updates. Their SHA-256 values are
`a2e9199935ee463bbeadb084bd718d7f6227b07c34eacfcd154963bd8bf9e6f1`
and `c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1`.

Each model ran once in its own network-disabled container on the same
L40S, driver 580.196.07, PyTorch 2.8.0+cu128, Transformers 5.14.1, BF16,
SDPA, seed 42, greedy `OCR:` and the ordinary dynamic cache. The 100
batches of eight followed the same manifest order. Times span opening
images through decoding after separate warmup. Peak memory covers the
PyTorch allocator. Shared host load may vary.

| Model | Seconds | Images/s | Batch p95 ms | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 11.936 | 67.02 | 146 | 1954 | 2182 |
| BPS specialist | 12.225 | 65.44 | 153 | 1954 | 2142 |
| Mixed | 12.277 | 65.16 | 157 | 1954 | 2142 |
| Printed base | 10.590 | 75.54 | 126 | 1944 | 2090 |

Prepare outside Git with Python 3.12.3 and Pillow 10.2.0. Point `IMAGES`
at the dataset's `Images` directory and `INPUT` at a new private directory.

```sh
umask 077
python3 -B -m unittest discover -s eval -p test_banglalekha.py
python3 -B eval/banglalekha.py prepare "$IMAGES" "$INPUT"
```

Follow the [reserved GPU procedure](../docs/OCR-BENCH.md) with the
[adapter commands](../finetune/ocr_adapter/README.md) at `fdbd5cd` and batch
size eight. Mount only the prepared input, pinned runtime and checkpoints,
reviewed scripts, a fresh output and the respective read-only adapter when
needed. Supply each finished `run` directory for aggregate scoring.

```sh
python3 -B eval/banglalekha.py compare "$INPUT" --v1 "$V1" \
  --specialist "$SPECIALIST" --mixed "$MIXED" --base "$BASE"
```

To roll back offline, reload unmodified v1 in a fresh process. The
[Gateway review](reader-gateway.md) found both checkpoints outside the
approved weight licences and rejected the native Reader request. No
service or application route changed.
