# Synthetic printed sources for study 91

The [generator](../../eval/print_panel91.py) prepares three separate
private panels. Only training may use `train`. A calibrator uses `fit`.
Keep `dev` for a single evaluation after freezing all model and
calibration choices. The generator and byte verifier need access to all
three panels. Consumers call `load` on one split and never need its
siblings.

The design follows [study 89](PANEL89.md). Each group contains four
ordinary phrases in four spacings, a target phrase with one or two
numeric codes at two character pitches, and one blank control. The
six-band page maps cross every ordinary spacing with every target view.
Each positive band has four placements and each blank has sixteen.
Keep all copies of a source together when sampling. Page scores measure
readings at supplied positions. They cannot measure discovery of text,
positions or reading order on unfamiliar pages.

| Population | Train | Fit | Dev |
| --- | ---: | ---: | ---: |
| Factorial replicates | 4 | 2 | 2 |
| Source groups | 1,024 | 512 | 512 |
| Distinct positive bands | 20,480 | 10,240 | 10,240 |
| Blank controls | 1,024 | 512 | 512 |
| All distinct bands | 21,504 | 10,752 | 10,752 |
| Page maps | 16,384 | 8,192 | 8,192 |
| Reference words before page reuse | 86,016 | 43,008 | 43,008 |
| Reference spaces before page reuse | 65,536 | 32,768 | 32,768 |
| Ordinary numeric words | 6,144 | 3,072 | 3,072 |
| Target code words | 6,144 | 3,072 | 3,072 |
| Placed words | 344,064 | 172,032 | 172,032 |

## Drawing the sources

Each replicate covers every combination of four regular or bold Noto
Sans or Serif faces, four sizes (23, 29, 35 and 41 pixels), four paper
styles (strong, faint, noise and rule) and four digit patterns
(Bengali, ASCII, alternating and block). Each of the 32 choices of four
optional compounds and one optional stock identifier occurs eight times.
The ordinary phrases have 13 through 18 words per group, respectively
in 8, 40, 80, 80, 40 and 8 groups per replicate. The target code starts
with zero in half the groups. In one eighth of the groups its two
halves repeat a decimal sequence. Balance the five insertion positions
within each split and within each nonempty combination of script,
leading-zero status and repetition status.

All three splits use the same study 59 development renderer and
spacing rules. Independent group hashes under
`receipt-panel-91.1` encode the split, replicate and index. The source
hash seeds draws of words, code strings, template orders, spacing,
paper and page order. Record all text and locations before measuring
foreground. No detector threshold, OCR result or candidate gap
limit determines group membership.

There are 2,134 possible canvases, 1,952–2,048 pixels wide and
105–126 pixels high. The original 15 heights gave only 1,455 sizes.
Adding seven heights gives the smallest extension at this width range
that can supply 2,048 unique dimensions. Share one shuffled stack of
sizes across splits. Reject a proposed blank PNG or dimensioned raster
matching an earlier inventory and take the next unused size before
drawing text. This happened six times in training, seven in fitting
and three in development. Half of all controls have one horizontal
rule. Preserve every blank, including one with a detector response.

## Independence and coverage

The canonical mapping of the 137 prior study 89 inventories and its
11 development inventories to file SHA-256 values has digest
`9c494ac76ca684bb1e270b8d8a90d6b70efc046a51c7713ee78ff2f84437efae`.
Only those sorted lists of opaque hashes are used from earlier studies.
There are no historical transcripts, images or predictions in the draw.

Use the first SHA-256 byte of each case-folded, punctuation-free lexical
family and both literal and zero-stripped ASCII decimal sequences. The
inclusive training, fitting and development ranges are 0–95, 96–127
and 128–159 respectively. Include both halves and the union of a code.
Protect leading-zero variants to 24 digits, the two digit scripts, stock
identifiers, price digits and complete labels. These checks do not
exclude every recurring substring or digit shape.

Only reusable headings, modifiers and items are eligible for historical
lexical overlap within the corresponding hash range. These families are
disjoint between the three new splits. The 178 reusable training families
also occur in study 59 training. The 57 fitting families are fresh. The
62 development families also occur in development inventories from
studies 59, 78 and 89. Every complete phrase and every compound family
must be fresh.

The historical compound deck left only 503 eligible Bengali and 577
English families for development. The design adds 18 place or merchant
suffixes per language before sampling. All splits share the expanded
component vocabulary. Keep the original 14-character limit and eligibility
tests. The generator source hash covers the additions and the receipt
records a separate hash of `NEW_SUFFIXES`.

| Fresh compound families | Bengali available | English available | Used per language |
| --- | ---: | ---: | ---: |
| Train | 8,122 | 8,267 | 1,536 |
| Fit | 3,576 | 3,590 | 768 |
| Dev | 989 | 1,044 | 768 |

Check all new inventories against one another as well as historical
inventories where available. The image fingerprints include PNG bytes
and dimensioned grayscale rasters. On positive bands subtract the
original background and fingerprint trimmed binary support with and
without empty columns. The compressed support must agree across the
four variants of the same phrase and differ across source phrases.

The legacy `Line.observe` conversion provides an extra comparison with
previous normalized crops. Record only detectable positives in
`crops.sha256`. Every ruled blank normalizes to the same horizontal bar
under this older estimator, including the ruled blanks from study 89.
Inventory this separately in `rule_only.sha256` and count it in the
receipt. The bar is never supplied as a model input. The actual blank
control images and dimensioned rasters must remain distinct. Historical
coverage varies. These tests cannot exclude all shared glyphs, templates,
components or visual similarities.

## Reproduction and isolation

Use the pinned image environment with Python 3.12.3, Pillow 10.2.0,
NumPy 2.5.5, RAQM 0.10.1, FreeType 2.13.2 and HarfBuzz 8.3.0.
The first build requires a new destination under a private directory
outside Git. The verifier regenerates every byte and never overwrites
the stage. The commands below use a new reproduction path.

```sh
umask 077
lab="$HOME/bengali-lab-1217"
out="$lab/panel91-reproduction"
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest eval.test_print_panel91
PYTHONHASHSEED=7163 taskset -c 24-27 python3 -B -m eval.print_panel91 "$lab" "$out" --workers 3
PYTHONHASHSEED=2917 taskset -c 24-27 python3 -B -m eval.print_panel91 "$lab" "$out" --workers 3 --verify
```

The Python entry point `make(root, out, verify=False, workers=3)` returns
one record per split. Its `receipt` field pins that split's
`summary.json`. The `inputs_sha256` field pins its anonymous manifest.
Each `inputs/` contains grayscale PNGs and a five-field manifest sorted
by ascending image digest. Only this directory is for blind observation.
The remaining files include private source plans, references, placements
and inventories. Use `load(out / split, receipt)` with an external
receipt digest to authenticate that split and get the two dictionaries
of grouped triples and page maps used in study 89. Triples hold the
zero-based manifest index, local reference and anonymous descriptor.

## Dry build receipts

A separate enumeration of the new sources found 8,960 distinct decimal
values. All 315,904 spellings with zero padding through 24 digits in
ASCII and Bengali were absent from historical label, word, value and
alias lists. The only permitted lexical intersections were 178 families
and 427 spelling variants with study 59 training, plus 62 families and
143 variants with each of studies 59, 78 and 89 development. Fitting had
zero intersections. The eleven regular inventories are pairwise disjoint
between splits. The separately recorded rule-only control hash is shared.

The robust foreground estimator found signal on all 40,960 positive bands
and no blank controls. This count alone says nothing about whether a
classifier can select the intended gaps or read the words correctly.

| Measured property | Train | Fit | Dev |
| --- | ---: | ---: | ---: |
| Candidate gaps | 406,058 | 197,989 | 209,062 |
| Maximum per band | 43 | 42 | 49 |
| Distinct positive ink patterns | 20,480 | 10,240 | 10,240 |
| After removing empty columns | 5,120 | 2,560 | 2,560 |
| Positive legacy uncut crops | 15,360 | 7,680 | 7,680 |
| Legacy ruled controls | 512 | 256 | 256 |

| Shared artifact | SHA-256 |
| --- | --- |
| Generator | `fb6b74fe9ac75d270331ba9f87f21a3bac7e354c25639bd701844b8cc7c9a4ba` |
| Additional suffixes | `3dbf3661f30a5350dff127e13e3221d197ce700148be3972ce621c04d384e262` |
| Rule-only inventory | `678270cfbe89c6b830d18caaeeee005b2c8010e668ca51794d1c82382101fe63` |

### Train

| Artifact | SHA-256 |
| --- | --- |
| `summary.json` | `9c20e79170f7a17b74b62ad148e998ece28661e1e13eb7277057690508faf330` |
| `sources.jsonl` | `5180e7eb45803673c0ef1676f6772e3a620ea1fdd05898af813b464857a9987d` |
| `inputs/manifest.jsonl` | `c7df5b8a4e09ad63e806cdaac9f5c9626466febc923fe6b87b8f18430e0070ee` |
| `manifest.jsonl` | `2a41ae55eeade361d918bce5b8ba03002706684843951524a044e8b03c4d72bb` |
| `pages.jsonl` | `04793ea12a0bece47c0d31e4feb1b3f97a1f7598626ca9bc7a1b10e40589318a` |
| `inventories.json` | `21a080ebf84556598c1b0316e3f9db4ab6ef0693d452328c1bd0881e158f1d09` |

### Fit

| Artifact | SHA-256 |
| --- | --- |
| `summary.json` | `ee2e6b2a6c70485631834eb9a528aac474cbca6628fb774f651a36844a25d743` |
| `sources.jsonl` | `3a01e77fb962697c1778e8ec9044f5e3b2ff8cab1280d1e22364df106661ea6e` |
| `inputs/manifest.jsonl` | `7eebd98eced8205781de5b7c490dd461e54f0466b046adb48187589be9f8431c` |
| `manifest.jsonl` | `0351c8a4f19e0ccb3a3a4193ec0deaa8d2fbaaa2b8c409b76551577503b53984` |
| `pages.jsonl` | `db6eb6f3bc571c2fc41f9d286e24b838eaebad2bc9e0eb0d175b4fb68b4328a4` |
| `inventories.json` | `a2943d7dd57098cc63e4d818a25148a0c63235146600254ffe267e85f6432900` |

### Dev

| Artifact | SHA-256 |
| --- | --- |
| `summary.json` | `692a8c90ed674fbdff3d85b7076535b1db041f6808096b3a4f2b4497a15d47c9` |
| `sources.jsonl` | `adeed0f53b3ef8d5a0e9a68748febe737c4b7a303f99f58e4ef400a93a6bcd91` |
| `inputs/manifest.jsonl` | `1e6af448863ed774410005c83b8dc73ae289bab1c5da937faeb333cac6c25016` |
| `manifest.jsonl` | `0d2e051cd6260016f39340c3777f0323d5eca75ea50ef0a6b46c3ec2986f2381` |
| `pages.jsonl` | `1bcd760fc52ddb1777eb5fb4ae3cef70017d29263dfa115894773a562ea5ff96` |
| `inventories.json` | `6ba64d8c6a6ea18765caf715bfab591ef67f5b19feb65fa43434071d343c5039` |
