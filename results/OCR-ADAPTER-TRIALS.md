# Handwriting adapters · 17 December 2026

**Do not replace handwriting v1.** A small attention adapter learned the
BPS handwriting task, including the original digit script. It lost most
of v1's ability to read sentences. A second experiment recovered much of
that ability and stopped answering on generated empty paper. The
[source-page audit](BN-CROP-AUDIT.md) subsequently identified seven
misassigned examples in the second experiment's training sample. The
results below describe those frozen runs before remediation. Keep both
adapters private and experimental. Both used the original 3,097 BPS
training lines. The subsequent [glyph audit](BPS-GLYPH-AUDIT.md) found
53 lines from compromised sheets. No new weights were published.

## Protocol and provenance

See the [training recipe](../finetune/ocr_adapter/README.md) and
[OCR runtime](../docs/OCR-BENCH.md). The printed base was
`1429249a4aff1455812af052e58701cf2462684c` and handwriting v1 was
`89dff80b34cb7c70e914d75deb67d3ab414a3c02`. Each experiment started from
a fresh v1. Only the text attention projections were adapted, with rank
16, scaling 2 and 2,506,752 trainable FP32 parameters. The frozen model
and inference ran in BF16 on one L40S. Teacher forcing covered the
assistant tokens and EOS. Projecting only the required hidden states
avoided allocating full prompt logits. Both runs used seed 1217, AdamW,
batch eight, two epochs, a 30-step warmup and a peak rate of 0.0002.
Both saved the final epoch. The source snapshots stayed read-only.

* [BPS2025 v3](https://doi.org/10.17632/mt6jfkxprj.3) supplied isolated
  glyphs composited into lines. Training used 3,097 images from 285
  sheet IDs, development 401 from 41, test 500 from 81. Sheet IDs are
  writer proxies. The digit bucket describes generator choices. The
  other bucket can also produce strings containing only digits.
* [BN-HTRd v4](https://doi.org/10.17632/743k6dm543.4) supplied handwriting
  lines. The 955 test lines came from 71 pages. Of the 71 writer folders,
  67 occurred in the historical train or validation data. Paired page
  intervals cannot establish performance for new writers.
* Test inference received images and hashes with no transcripts. Both
  test sets stayed out of training and settings selection. No Reader
  examples, private scans or noncommercial datasets entered the mixes.
* Each inference used RGB, `OCR:`, greedy decoding, the ordinary KV cache
  and a cap of 256 tokens, batch eight unless specified. Both unadapted
  BN runs used `f8c3cd8`. The rest used `5ea3074`, which also retained
  untrimmed text and per-image prompt counts. The common comparison uses
  the stripped reading. Roll back by discarding the merged process and
  reopening the pinned unmodified parent.

| Run | Training code | Updates | Seconds | Images/s | Peak allocated / reserved MiB | BPS dev loss, epochs 1 → 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BPS specialist | `7d9ef81` | 776 | 140.68 | 44.03 | 5,391 / 6,498 | 0.1555 → 0.1393 |
| First mixed | `fdbd5cd` | 1,290 | 366.74 | 28.13 | 10,779 / 19,986 | 0.1582 → 0.1364 |

Times include the two validation passes and saving. Loss is negative
log likelihood per supervised token. The first mixed run added 1,549
historical BN lines and 512 invented, text-free backgrounds per epoch.
It supervised 512 empty answers among 92,553 target tokens per epoch.
BN validation loss rose from 0.7238 to 0.7446 and paper loss fell from
0.00359 to 0.00176. The corpus, training volume and schedule changed
together, so this comparison does not isolate the contribution of each.

The SHA-256 of each adapter was checked against the saved training report.

| Adapter | SHA-256 |
| --- | --- |
| BPS specialist | `a2e9199935ee463bbeadb084bd718d7f6227b07c34eacfcd154963bd8bf9e6f1` |
| First mixed | `c648c5525084582c645699b1a35b480d207bc95581308049bc17aee355071ab1` |

## First comparison on the two original tests

The [line scorer](../finetune/ocr_adapter/score.py) at `54b838e` uses
`hw_score.hn` on references and predictions, including NFC, whitespace
and punctuation cleanup, followed by the repository grapheme scorer.
CER and GER pool code point and grapheme edits respectively. Exact
counts use the same normalization. Numeral scripts stay distinct.
Low overlap counts nonempty answers with less than 30% character
multiset overlap, excluding spaces and dividing by the longer length.
It can miss plausible fabricated text. No result below was empty.

| Set | Model | Exact | CER % | Grapheme edits | GER % | Conjuncts correct | Low overlap | Cap hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BN, 955 | Printed base | 148 | 26.847 | 7,291 / 25,748 | 28.317 | 1,270 / 2,323 | 6 | 0 |
| BN, 955 | v1 | 512 | 5.051 | 1,478 / 25,748 | 5.740 | 2,085 / 2,323 | 2 | 0 |
| BN, 955 | Specialist | 17 | 25.622 | 8,514 / 25,748 | 33.067 | 730 / 2,323 | 9 | 4 |
| BPS, 500 | Printed base | 28 | 93.892 | 7,189 / 8,277 | 86.855 | — | 230 | 10 |
| BPS, 500 | v1 | 9 | 105.803 | 8,163 / 8,277 | 98.623 | — | 359 | 8 |
| BPS, 500 | Specialist | 292 | 4.828 | 401 / 8,277 | 4.845 | — | 0 | 0 |

The largest regression was on the 455 conjunct-rich lines. Exact matches
fell from 218 for v1 to **one** for the specialist. Across all BN lines,
the change in GER was +27.33 percentage points, with a descriptive paired
95% interval of +23.37 to +32.01. On BPS the change was −93.78 points
(−109.79 to −80.10). Each interval resamples whole pages or sheet IDs
jointly 2,000 times with seed 1217. Insertions can exceed the number of
reference units.

On the 222 digit-generator lines the specialist achieved 173 exact
matches and 100 edits in 3,275 graphemes (3.05%). v1 had eight exact
matches and 3,491 edits (106.60%). See the separate
[BanglaLekha study](BANGLALEKHA-NUMERALS.md) for single digits, four-digit
forms, leading zeros and the effect of digit-script substitutions. Even
the specialist missed 82 of the 400 four-digit strings on that source.

### Warm inference on one L40S

Times include preprocessing and generation after model loading and one
warmup batch. Early stops and long repetitions both affect throughput.
The p95 is for a batch, not a client call. Peak memory is the PyTorch
allocation. Another lab job could use the other card on this host.

| Set | Model | Seconds | Lines/s | Batch p95 ms | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| BN | Printed base | 58.91 | 16.21 | 642 | 2,981 |
| BN | v1 | 65.96 | 14.48 | 728 | 3,042 |
| BN | Specialist | 75.61 | 12.63 | 897 | 3,042 |
| BPS | Printed base | 42.49 | 11.77 | 2,307 | 2,050 |
| BPS | v1 | 37.81 | 13.23 | 2,321 | 2,065 |
| BPS | Specialist | 24.65 | 20.28 | 495 | 2,065 |

At batch 16 on the separate [16 text-free controls](OCR-GPU-TRIALS.md)
the specialist emitted letters or numbers in every case and reached
the cap 13 times. It used 3,501 generated tokens over 2.43 seconds.
It is unsafe to treat a successful decode as evidence that a crop
contains writing.

## First mixed experiment on development inputs only

The [development scorer](../finetune/ocr_adapter/development.py) at
`54b838e` kept the original test sets separate. Blank paper has no
reference units, so it has no error-rate denominator. All three models
used the same four development manifests in the same order within a set.

| Input | Metric | v1 | Specialist | First mixed |
| --- | --- | ---: | ---: | ---: |
| BPS, 401 | Exact / GER % | 8 / 103.080 | 264 / 3.990 | 275 / 3.611 |
| BPS | Low overlap / cap hits | 295 / 7 | 0 / 0 | 0 / 0 |
| Historical BN, 608 | Exact / GER % | 313 / 19.936 | 19 / 61.057 | 300 / 20.632 |
| Historical BN | Empty / low overlap / cap hits | 0 / 14 / 0 | 0 / 65 / 16 | 13 / 10 / 0 |
| Printed, 128 | Exact / grapheme edits of 2,596 | 96 / 50 | 32 / 269 | 96 / 105 |
| Printed | Changed digit strings | 16 | 24 | 22 |
| Paper, 96 | Nonempty / alphanumeric / cap hits | 96 / 91 / 0 | 96 / 89 / 55 | 0 / 0 / 0 |

The first mixed adapter emitted EOS alone on all 96 paper images.
Training and development backgrounds came from the same generator.
Its 13 empty readings on BN occurred on incorrectly cut examples. The
[writer 9 replay](BN-WRITER9-SENSITIVITY.md) separates this defect from
model behavior. Do not remove those rows from the historical table.
The [published v2 comparisons](FINETUNE-V2-RESULTS.md) used different
training recipes and evaluation conditions. These numbers do not rank
v2 checkpoints or establish readiness on actual forms.
