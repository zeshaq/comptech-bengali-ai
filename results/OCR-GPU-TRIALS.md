# Printed OCR and GPU batching, 17 December 2026

For offline printed-line work, the base model at batch 16 processed
**44.64 lines/s** on the 256 test images. This was **6.42×** its singleton
rate and all raw texts matched the singleton outputs. It made errors on
11 mixed-script lines. Keep both numeral scripts in original readings and
verify critical numbers against the image. The handwritten model's printed
results cannot establish its accuracy on handwriting.

## Protocol

[Reproduction and metric definitions](../docs/OCR-BENCH.md) describe the
offline harness at `5ea307457ce9f1759e3238ab261bd5ff54892015`, synthetic
protocol at `d555d3c75b923f18b4518cc602c7500168765bb8` and aggregate
scorer at `18de3482fcc9c9cea04bcbc84ffd29471e1c4ca9`. The shared
`eval/gcer.py` SHA-256 is
`f66f744e2987b738f0628bdec4e56ad9d571787872e162253626c025e039933e`.
No Reader holdouts or application traffic were used.

* Printed base was [PaddleOCR-VL-1.6-Bangla](https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/tree/1429249a4aff1455812af052e58701cf2462684c) at `1429249a4aff1455812af052e58701cf2462684c`.
* Handwriting v1 was [Comptech PaddleOCR Bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla/tree/89dff80b34cb7c70e914d75deb67d3ab414a3c02) at `89dff80b34cb7c70e914d75deb67d3ab414a3c02`.
* Both snapshots have a CC BY-SA 4.0 licence and an upstream Apache 2.0
  notice. Keep both for review before distribution or deployment.
* One L40S on GPU-1, driver 580.196.07. A second device on the host was
  available to other jobs, so host load could vary. Python 3.11.13,
  PyTorch 2.8.0+cu128, Transformers 5.14.1, BF16, SDPA for vision and
  text, RGB then `OCR:`, seed 42, greedy decoding, KV cache and a 256-token
  cap. We verified the built-in loader reads `mrope_section` despite its
  configuration warning. No checkpoint Python ran.
* Rendering used Python 3.12.3, Pillow 10.2.0, FreeType 2.13.2 and
  libraqm 0.10.1. Image hashes are part of the manifest. All three sets
  contain invented examples, independent of the earlier four-page trial.

| Corpus | Images | SHA-256 of manifest.jsonl |
| --- | ---: | --- |
| Development | 128 | `a2d0a196440ea28535cc462529ee91809bd39870b69eafdb3ff040e4bf124816` |
| Printed test | 256 | `66de6ef5fa6fe25c7c05618fe99f474372acb5c6808f905703dbc524bb03ba97` |
| Text-free controls | 16 | `8791a26a03ef91ee808d4e98925ebeaac6892bcc6148b72f42b5d140d8417e44` |

## Printed test

The batch sizes and test corpus were fixed before the development sweep.
Each of the 64 source strings has four renderings. Exact lines use the same
NFC, whitespace and danda normalization as the edit scores. The denominators
are 7,032 code points, 4,984 graphemes, 1,176 words and 160 lines with digits.

| Model | Batch | Exact / 256 | Code point errors | Grapheme errors | Word errors | Changed digit lines | Still changed after script mapping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1 | 245 | 20 | 20 (0.40%) | 11 | 11 | 9 |
| Base | 16 | 245 | 20 | 20 (0.40%) | 11 | 11 | 9 |
| v1 | 1 | 197 | 209 | 204 (4.09%) | 105 | 47 | 13 |
| v1 | 16 | 196 | 205 | 202 (4.05%) | 104 | 48 | 13 |

The base model's 11 errors were all on mixed-script lines from four source
strings. For nine lines, mapping each digit to its decimal value still left
a different digit sequence. This diagnostic preserves leading zeroes and
ignores separators. Neither checkpoint added digits to a line without them.

| Model and batch | Bangla grapheme errors | Mixed grapheme errors | English word errors | Clean grapheme errors | Degraded grapheme errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base 1 and 16 | 0/3068 | 20/836 | 0/172 | 9/2492 | 11/2492 |
| v1 1 | 117/3068 | 79/836 | 12/172 | 105/2492 | 99/2492 |
| v1 16 | 118/3068 | 76/836 | 12/172 | 102/2492 | 100/2492 |

Batch 16 changed three raw v1 outputs and lost one exact line even as
aggregate grapheme errors fell by two. Neither model had empty predictions,
generation failures or token cap hits on the printed test. Times below
use the same definitions as the development sweep.

| Model | Batch | Seconds | Lines/s | Tokens/s | p50 ms | p95 ms | Alloc. MiB | Reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1 | 36.832 | 6.95 | 120.28 | 141 | 209 | 1775 | 1804 |
| Base | 16 | 5.734 | 44.64 | 772.55 | 356 | 426 | 2185 | 2426 |
| v1 | 1 | 37.170 | 6.89 | 119.99 | 143 | 208 | 1776 | 1824 |
| v1 | 16 | 7.150 | 35.80 | 624.15 | 440 | 631 | 2208 | 2642 |

## Development sweep

Each row is one measured pass after warming up the first batch. Timings
span opening images through decoding text. Token counts include EOS and
exclude padding after it. Latencies are for a complete batch in milliseconds.
Memory is peak PyTorch allocation and reservation in MiB. Changes count
raw decoded strings differing from that model's singleton run. There were
2,596 reference graphemes and no aborted runs, empty results or cap hits.

| Model | Batch | Seconds | Lines/s | Tokens/s | p50 ms | p95 ms | Alloc. | Reserved | Edits | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1 | 20.550 | 6.23 | 122.58 | 155 | 272 | 1766 | 1778 | 17 | 0 |
| Base | 4 | 6.830 | 18.74 | 368.80 | 205 | 344 | 1850 | 1946 | 17 | 0 |
| Base | 8 | 5.075 | 25.22 | 496.38 | 257 | 391 | 1959 | 2220 | 17 | 0 |
| Base | 16 | 3.823 | 33.48 | 659.37 | 473 | 513 | 2175 | 2420 | 17 | 1 |
| Base | 32 | 2.731 | 46.87 | 923.03 | 681 | 686 | 2613 | 3112 | 17 | 1 |
| Base | 64 | 2.229 | 57.43 | 1131.15 | 1109 | 1119 | 3475 | 3640 | 17 | 1 |
| v1 | 1 | 22.010 | 5.82 | 114.45 | 153 | 274 | 1767 | 1798 | 50 | 0 |
| v1 | 4 | 6.938 | 18.45 | 363.24 | 208 | 356 | 1854 | 1978 | 49 | 1 |
| v1 | 8 | 5.205 | 24.59 | 484.00 | 255 | 408 | 1971 | 2284 | 50 | 0 |
| v1 | 16 | 4.248 | 30.13 | 593.23 | 531 | 534 | 2196 | 2546 | 50 | 1 |
| v1 | 32 | 3.200 | 40.00 | 787.26 | 797 | 810 | 2654 | 3360 | 50 | 0 |
| v1 | 64 | 2.717 | 47.12 | 928.03 | 1354 | 1363 | 3560 | 4478 | 50 | 2 |

Batch 8 completed about four times as many lines per second as batch 1
and matched all singleton texts on this development set. Larger batches
reached higher throughput, with up to two changed strings. At batch 64
only two timings contributed to each model's percentiles. These short
runs do not characterize tail latency under serving load.

## Text-free controls

Both models returned nonempty strings on **all 16** text-free crops.
The base gave punctuation alone on 12, numbered markers on three and
a word on one. V1 emitted Bangla phrases on all 16. Neither model hit
the cap. These failures are excluded from the printed denominators.

| Control | Images | Base outputs with letters or numbers | v1 outputs with letters or numbers |
| --- | ---: | ---: | ---: |
| Blank | 4 | 2 | 4 |
| Horizontal rule | 4 | 0 | 4 |
| Dark edge | 4 | 1 | 4 |
| Pen-like marks | 4 | 1 | 4 |

One warmed batch of 16 took 234 ms for base and 459 ms for v1, with
2,171 and 2,190 MiB peak allocated. A single batch cannot establish
latency percentiles. Content checks remain essential even for a model
with low printed error rates. Document Reader needs an independently
validated way to reject non-text regions and preserve uncertain readings
for review. A successful generation is insufficient evidence of text.

## CUDA graph pilot

On the same 128 development images, CUDA graph replay increased median
batch 16 throughput by **24.9% for base** and **22.6% for v1** over the
ordinary dynamic cache. Every prediction file at batch 16 was byte-identical
across the three cache modes and three passes for that model. The base
singleton graph run changed one digit-bearing line relative to dynamic
decoding. The static control produced the same change. This rules out
assuming that changing cache mode always preserves readings.

The [experimental runner](../scripts/bench_ocr_graph.py) at
`e6eef72e52ead927380416c12f1f306c0a22e240` captures one-token decode on a
static KV cache. The static control runs the same cache without graph replay.
The dynamic control uses the ordinary runner above. The [experimental
scorer](../eval/score_ocr_lines.py) at `d7b7f84` verified the paired controls
and replay counts. The printed test set and Reader examples were excluded.

| Model | Batch | Mode | Lines/s | Min–max | Batch p95 ms | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Base | 1 | Dynamic | 6.23 | — | 272 | 1766 | 1778 |
| Base | 1 | Static | 5.43 | — | 315 | 1775 | 1786 |
| Base | 1 | Graph | 12.40 | — | 126 | 1783 | 1842 |
| Base | 16 | Dynamic | 33.48 | 33.47–33.72 | 488 | 2175 | 2420 |
| Base | 16 | Static | 33.13 | 32.35–33.72 | 500 | 2322 | 2602 |
| Base | 16 | Graph | 41.83 | 41.73–42.13 | 387 | 2335 | 2692 |
| v1 | 16 | Dynamic | 29.62 | 29.42–30.13 | 550 | 2196 | 2546 |
| v1 | 16 | Static | 29.47 | 29.37–29.55 | 548 | 2345 | 2764 |
| v1 | 16 | Graph | 36.31 | 35.89–36.37 | 445 | 2357 | 2812 |

Batch 16 reports medians of three warmed passes per mode and the maximum
peak memory. The first dynamic pass is the sweep above. Two further rounds
varied the order. Each pass has eight batch timings, so its p95 is the
slowest batch. The singleton pilot ran once per mode and achieved 1.99×
the dynamic throughput. All modes recorded 17 grapheme errors for base
and 50 for v1. No development response was empty or hit the token limit.

Each graph pass captured once. Replay counts including warmup were 2,409
for the base singleton and 304 and 305 for base and v1 at batch 16.
A separate stress check reordered 35 development images, enlarged two and
used batch 8 with a final batch of three. Its manifest SHA-256 was
`f2361de364169fc9f6c6cbd51d372459b451f37cb5f66e94cec8a2b88fde2270`.
Padded width grew from 187 to 389 tokens. Each model made three captures
and 135 replays including warmup. Static and graph prediction files matched
byte for byte despite both cache replacements. The mutable cache is for one
worker only. These short trials leave concurrent serving untested.

## Release decision

Keep the existing routes. The [Gateway review](reader-gateway.md) found
that both checkpoints fall outside the approved model weight licences.
This was offline model evaluation with no service or deployment.
For offline rollback, select the ordinary runner at batch 1 and rerun the same
verified snapshot, prompt and manifest in a fresh directory. Published
handwriting v1 remains separate from the printed base. Do not infer
production capacity, handwriting accuracy, reader geometry or gateway
latency from these synthetic lines.
