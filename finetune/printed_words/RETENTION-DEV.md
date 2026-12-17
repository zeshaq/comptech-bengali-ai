# Retention48 printed-field development set

This diagnostic measures whether a change to a printed recognizer preserves ordinary Latin letters and distinguishes possible letter–digit confusions while reading mixed numerals. All 3,072 fields are invented. Each image is one already located word. Use the same foreground and the single all-ink word crop for each model, with every cut suppressed. No recognizer, predictions, Reader images, or evaluation labels entered generation. This set is available for development decisions. It cannot establish independent transfer or service readiness.

## Matched design

Each kind has 256 groups, crossing four faces, four sizes and 16 variations. Compare models on identical images. Keep every view together when resampling by group. Report each kind and view separately. The four kinds have unequal numbers of images.

| Private `kind` | Ordered `view` names | Fields | Matched change |
| --- | --- | ---: | --- |
| `ordinary` | `a`, `b` | 512 | One Latin vowel or consonant exchanged for another of its class in a 5–9 letter string |
| `lookalike` | `letter`, `alternate` | 512 | One potentially digit-like Latin letter and a second letter in the same Latin context |
| `substitution` | `letter`, `alternate`, `ascii`, `bengali` | 1,024 | One slot among 6–10 positions varies across two letters and the same decimal digit in two scripts |
| `number` | `ascii`, `bengali`, `ascii_mixed`, `bengali_mixed` | 1,024 | The same 6–10 digits with four script patterns |

The first two kinds have letters only. Alternating vowels and consonants provide invented contexts. `ordinary` uses ordinary changes at the targeted slot and permits visually ambiguous letters elsewhere. In both lookalike conditions, each fixed entry in `PROFILES` contains a hypothesized confusable letter, another letter and an ASCII digit. Every profile occurs once per style in each condition. These are design hypotheses. Similarity depends on font, and the alternate can also be confusable. Substitution groups have 128 ASCII and 128 Bengali surrounding contexts. The `ascii` and `bengali` views there describe the edited position alone.

In `number`, `ascii_mixed` switches the indicated positions to Bengali. `bengali_mixed` switches the same positions to ASCII. One position, alternating positions, a suffix and a sparse sample of three positions each account for 64 groups. The resulting patterns can overlap across these construction rules. The staged 256 values include 74 with leading zeroes and 169 with adjacent repeats. Those cohorts overlap.

Compare exact strings, paired gains and regressions, and the number of groups with every view correct. In the two Latin kinds report digit intrusions. For position accuracy require the correct length before comparing the targeted character. Keep omissions and length changes in the denominator. In the digit-only views report exact digits with script and, separately, exact decimal sequences with script folded and leading zeroes preserved. Reject letters and other non-digits for that second metric. The alphanumeric views require literal transcription. Stripping letters is only an exclusion check.

## Input and reference schema

Both manifests are ordered by PNG SHA-256. `inputs/` alone goes to inference. Its `manifest.jsonl` contains only `id`, `img`, `image_sha256`, `width` and `height`. The id equals the image digest and the filename is that digest plus `.png`. Keep all other files local. The reference `manifest.jsonl` adds these fields.

| Field | Meaning |
| --- | --- |
| `group` | Stable 24-hex group identifier. Group by this field regardless of row order. |
| `kind`, `view`, `label` | Condition, view within the group and literal ordered transcription |
| `index` | Zero-based Unicode codepoint position of the single change or a designated changed slot for `number` |
| `switches` | Sorted zero-based changes, always including `index`. For `number`, compare each pure script to its corresponding mixed view. For the other kinds this is exactly `[index]`. |
| `face`, `size` | Paired Latin/Bengali Noto face and pixel size |
| `slots` | One tight original-frame box per rendered character in label order |
| `words` | One object with `text` equal to `label` and `box` covering the full rendered ink |

Coordinates are half-open `[left, top, right, bottom]` and include every pixel differing from the uniform background. The foreground detector has its own threshold and can produce a tighter crop. Neither reference boxes nor margins enter inference.

## Controls and limitations

The generator uses the existing Noto Sans and Serif Latin/Bengali regular and bold fonts at 24, 30, 36 and 42 px. It verifies all eight font digests. Each slot is rendered separately on a shared baseline. Advances accommodate the widest variant at each position. Margins of 8–15 px, paper values of 233–255 and ink values of 10–68 are shared within each group. This isolates edits at the source image. It omits natural kerning and ligatures. The thresholded crop and normalization may change surrounding pixels after an edit. Clean high-contrast invented fields cannot measure whitespace detection, page layout, natural language prevalence or handwriting.

A separate disk check compared all 3,584 unordered within-group pairs, confirming visible changes at edited slots and identical pixels elsewhere. Every slot retained thresholded ink. All 3,072 normalized crops were unique. The unchanged recognizer preprocessing rescales to 28 px ink height with a 248 px width cap. The natural scaled width exceeded that cap on 5 ordinary, 9 lookalike, 29 substitution and 53 number fields. All are retained. The shortest margin above the CTC requirement including consecutive identical codepoints was 15 frames. These are input checks only.

## Separation and byte replay

Only three prior digest inventories are consulted. Each entry in the first is a UTF-8 word or punctuation-stripped core hash. Generated words contain no punctuation. The literal, lowercase, uppercase and initial-capital forms are checked against that inventory. New labels are unique even after case folding. These checks establish exact disjointness against the supplied digests and do not rule out shared substrings.

For every digit-bearing label, collect decimal characters in order, map to ASCII and hash the resulting UTF-8 sequence with SHA-256. Preserve leading zeroes. Each key must have first byte below 192, inside the synthetic training partition, and must be absent from both prior numeric lists and all other groups. This gives 768 private keys, one per number group and two per substitution group including the shorter sequence with the letter removed. Keep `values.sha256` and `words.sha256` out of later training pools.

| Guard | Entries | SHA-256 |
| --- | ---: | --- |
| `printed-scratch01/exclusions25/words.sha256` | 38,323 | `d951250caf4f56b9db047df182b1f0d165b53bcddfc7a170de71f81d02f03d73` |
| `prior42-values.sha256` | 25,701 | `228b7afe3c90f9a0ed53da419ca8422277949a8113c23dc499fa35bd87a53b2d` |
| `numeral42/values.sha256` | 12,288 | `ff691d956e9c83655c2ca4d3f22509b46146734f12487623a366e2578190a758` |

The reference environment used Python 3.12.3, NumPy 2.5.5, Pillow 13.0.0, RAQM 0.11.0, FreeType 2.14.3 and zlib 1.3. Run from this directory with the pinned fonts and a private lab parent outside Git. Verification regenerates every file in memory, checks the complete inventory and compares all bytes. Omit `--verify` only for first creation at a fresh destination.

```bash
umask 077
python -B -m unittest -v test_retention_dev
lab="$HOME/bengali-lab-1217"
python -B retention_dev.py "$lab/retention48" \
  --words "$lab/printed-scratch01/exclusions25/words.sha256" \
  --prior "$lab/prior42-values.sha256" \
  --numerals "$lab/numeral42/values.sha256" --verify
```

| Frozen file | SHA-256 |
| --- | --- |
| `retention_dev.py` | `bfd5a084ad4bc18e814ab00162929952ed99397f5672617d7c2e6b8b87933389` |
| `inputs/manifest.jsonl` | `4aa03e13ecc89ca41d3e4a37c6cf3bb911f7c8f490851d352c20e1a1544b80ad` |
| `manifest.jsonl` | `c4d408e95bb5ce20f1bc73cf98401780e4c1ea562e7c80279c868fec5e48ae23` |
| `words.sha256` | `815bd92d5dc599a260ce3f579e66bb2b955538f5651749276c655d648294ed47` |
| `values.sha256` | `3657999ca801c07354ae03e99773249985bfca620dc98e033211ecd2749f88d8` |
| `summary.json` | `e6486c3e38744f614e470bd680cac686a588e129122c63797c3153270dddb5b2` |
