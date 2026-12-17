# Bengali syllables for printed word recognition

`printed-syllables-1` adds a **training-only** set of invented, single-word
images for the scratch reader. The goal is to vary adjacent letter shapes
around conjuncts and vowel signs. These orthographic exercises can accidentally
form existing words. They carry no linguistic meaning or estimate of natural
spelling frequency. Use the boxes for recognition crops only. This set has no
blank, detection or inter-word gap targets.

## Sampling plan

Each word has 2–5 orthographic units, one of which is the scheduled focus.
Each of four lengths is crossed with Noto Sans Bengali and Noto Serif Bengali
in regular and bold weights. Each of those 16 combinations has 3,750 samples.

| Focus | Inventory | Per length and face | Total |
| --- | ---: | ---: | ---: |
| Two- or three-consonant conjunct | 100 + 20 | 120 × 11 × 2 | 42,240 |
| Single consonant, including three nukta bases | 35 | 35 × 11 × 2 | 12,320 |
| Independent vowel, initial | 11 | 11 × 28 | 4,928 |
| Khanda ta (ৎ), final | 1 | 32 | 512 |
| **Total** | **167** | **3,750** | **60,000** |

[syllables.py](syllables.py) pairs every selected conjunct with an ordinary
spelling containing that complete cluster, including ক্ষ, জ্ঞ, ঙ্ক, শ্র, ত্ত্ব,
ন্দ্র and ষ্ট্র. A witness is excluded as a bare training word. Every simple
consonant and conjunct appears with its inherent vowel and each of
`া ি ী ু ূ ৃ ে ৈ ো ৌ`, including signs drawn before or around the base. For a
given base, sign and length, allowed focus positions differ in count by at
most one across the four faces. Initial consonants and conjuncts use narrower
lists. Independent vowels occur only initially and খণ্ড ত only finally.

Context uses simple bases with at most one vowel sign. A word of at least
three units may have one additional two-consonant conjunct. At most one
ordinary context consonant also takes ঁ, ং or non-final ঃ. Roughly one fifth
of surfaces have edge punctuation, including parentheses, paired apostrophes,
a leading hash or a trailing punctuation mark. The 20-code-point limit
includes punctuation. NFC retains the decomposed nukta spellings of ড়, ঢ়,
য়. There are no invisible join controls or free-standing signs.

## Rendering and exclusions

The generator reuses [vocabulary.py](vocabulary.py) and [render.py](render.py).
It never reads a corpus manifest. Both frozen exclusion files are required.
Each is a sorted, unique list of lowercase SHA-256 digests. Additional lists
can be supplied by repeating the corresponding flag.

| Guard | Entries | File SHA-256 |
| --- | ---: | --- |
| NFC word surfaces and edge-stripped variants | 38,323 | `d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73` |
| PNG byte hashes | 35,968 | `5d1e14aa138aac9cd44d57ce8603e0a52eea1ef8ffeedc23c2a8f8f9ae5626be` |

Every proposed surface and bare core is checked by hashing its UTF-8 bytes.
Cores are unique across all fonts and punctuation variants in one stage.
PNG bytes must also be unique and absent from the image guard. Within a stage
the generator rejects repeated decoded grayscale rasters and repeated glyph
ID sequences in the same face. Exact exclusion hashes cannot detect similar
spellings, alternative encodings or near-duplicate images across stages.

HarfBuzz checks all 1,705 consonant/sign combinations per face, independent
vowels, খণ্ড ত and each generated label. Missing glyphs, dotted circles,
unjoined visible viramas and indistinguishable vowel states fail the checks.
These are shaping checks only. An orthographically possible spelling may
still be unusual or visually confusable.

Pillow with RAQM draws one word at a time at 22–48 px, stepping down if
needed to fit margins within 1,440 × 108. The six paper styles use the
training background for the zero-based row index. Each half-open ink box is
measured against this background after compositing.

## Offline staging

Use a local Python with Pillow/RAQM and GI HarfBuzz bindings, the repository
regular fonts and pinned Noto Bengali bold TTFs in the system Noto directory.
The smoke check used Python 3.12.3, Pillow 10.2.0, RAQM 0.10.1 and HarfBuzz
8.3.0. Set `GUARDS` to the private exclusion directory and `SMOKE` and
`FULL` to different fresh paths outside Git. Run from the repository root.

```sh
umask 077
python3 -B -m unittest discover -s finetune/printed_words -p test_syllables.py
python3 -B finetune/printed_words/syllables.py "$SMOKE" \
  --deny "$GUARDS/words.sha256" --deny-images "$GUARDS/images.sha256" --smoke
python3 -B finetune/printed_words/syllables.py "$FULL" \
  --deny "$GUARDS/words.sha256" --deny-images "$GUARDS/images.sha256"
```

Use only a completed full stage for training. The smoke set is for checking
the loader, may overlap the full set and must never serve as validation.
`summary.json` is written last and records the code, fonts, libraries, guard
and manifest hashes, the original 146-symbol alphabet and `splits.train`.
That split's `lengths` counts words per image, always one. See
`coverage.syllables` for unit counts. Latin letters and numerals are
intentionally absent from these images.

* `train/manifest.jsonl` holds the image metadata, `blank=false`, the label
  and one matching word with its measured box.
* `train/inputs/manifest.jsonl` holds only id, PNG filename, image SHA-256,
  width and height. Each grayscale PNG is named by its digest in this folder.
* `train/labels.sha256` and `train/images.sha256` list the sorted surface
  and PNG hashes. Keep all stage files private and outside the repository.

## Checks with the frozen guards

The complete in-memory plan produced 60,000 distinct cores with 2–19 code
points per surface and 69 observed symbols covering all Bengali letters in
the training alphabet. It contained 46,676 words with conjuncts and 12,021
with punctuation. Each shaped word had a unique glyph sequence within its
face. These counts describe the text and shaping pass only.

The 512-image smoke run produced 128 images per face and 128 per length,
371 words with conjuncts and 98 with punctuation. All 512 PNG hashes,
anonymous rows, surface and bare exclusions, and pixel-difference boxes
were checked independently. Its training manifest SHA-256 is
`9c5d49cf812dc5eb299ff9ecdebcb1e905aa6bb960edcc43dc30c23a844d4869`
and summary SHA-256 is
`c4b5589ed4826a56d1dee2a4b3265fb1e08a1ee51b5be8d776c4e2996a9fab0a`.
Recognition accuracy requires separate evaluation.
