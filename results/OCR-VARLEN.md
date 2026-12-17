# Packed vision attention and CUDA graph decoding

**Keep the stock vision path for comparisons requiring identical OCR.**
Packing added 2.38–3.46% measured throughput but changed five readings,
including two previously correct printed digit sequences. With stock
vision, switching from dynamic decoding to the existing static-cache CUDA
graph path sped up handwriting by 23.57% and print by 25.77%. All four
prediction files for each of those decoder comparisons matched byte for
byte. That finding is limited to these development inputs and settings.

## What changed in the readings

The [offline protocol](../docs/OCR-VARLEN.md) compares the original
vision attention with one native variable-length attention call per
vision block and batch. Both decoders produced the same differences.
Each mode reproduced its prediction file in the reverse-order sweep,
so the counts below use each image once. All runs returned nonempty
answers and none reached the 256-token cap.

| Development input | Vision | Exact lines | Grapheme edits / reference | Word edits / reference | Correct digit values | Correct digits with script |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BN handwriting, v1 | Stock | 311/499 | 488/11,850 | 285/3,043 | 24/28 | 23/28 |
| BN handwriting, v1 | Packed | 313/499 | 487/11,850 | 283/3,043 | 24/28 | 23/28 |
| Print, base | Stock | 113/128 | 17/2,596 | 15/640 | 115/128 | 115/128 |
| Print, base | Packed | 112/128 | 18/2,596 | 16/640 | 113/128 | 113/128 |

* Three BN readings changed across two writer folders. Two became exact.
  The third remained wrong and gained a grapheme error. All three
  references were digit-free. Neither path invented digits on any of
  the 471 such lines.
* Two print readings changed across different references. One lost an
  exact line. The other was already wrong despite matching the ordered
  digits. Both **lost the correct digit values**. One substitution
  turned a digit into a non-digit. The other did the reverse. Neither
  was a script-only change.
* Raw, trimmed and normalized changes identified the same rows. Exact
  uses handwriting normalization for BN and the printed NFC, spacing and
  danda rules for print. Digit checks take decimal characters in order
  from raw text. No multi-digit reference sequence began with zero.
  These checks ignore decimal points, signs and currency units.

The paired changes below are packed minus stock in percentage points.
Brackets contain descriptive 95% ranges from all 256 ordered resamples
of four BN folders or 10,000 seeded resamples of 32 print strings with
their four views kept together. Omitting each BN folder in turn gave
the ranges in the last column. Four folders and four repeating print
templates limit inference.

| Metric | BN | Print | BN omit-one range |
| --- | ---: | ---: | ---: |
| Grapheme error rate | −0.0084 [−0.0215, 0] | +0.0385 [0, +0.1300] | −0.0126 to 0 |
| Word error rate | −0.0657 [−0.0977, 0] | +0.15625 [0, +0.5172] | −0.0793 to −0.0493 |
| Exact line rate | +0.4008 [0, +0.5935] | −0.78125 [−2.34375, 0] | +0.2874 to +0.4988 |

## Timing and memory

Each split ran in the table order, then in reverse, with fresh processes
on the same L40S. Batch eight gave 63 BN batches including the three-line
tail. Batch 16 gave eight print batches. Every batch mixed projected
lengths. All modes used the `OCR:` prompt and greedy decoding. Pooled
rates divide total images by total measured seconds. Timing includes
image reads, preprocessing, generation and text decoding. It excludes
loading, warm-up, output writes and the separate feature audits. Peaks
are Torch allocated and reserved memory in MiB. They do not measure
device headroom.

| Input | Vision / decoder | Seconds, sweep 1 / 2 | Images/s pooled | Tokens per sweep | Peak allocated / reserved |
| --- | --- | ---: | ---: | ---: | ---: |
| BN | Stock / dynamic | 30.946 / 30.002 | 16.37 | 11,304 | 2,500 / 4,274 |
| BN | Packed / dynamic | 29.404 / 29.506 | 16.94 | 11,303 | 2,500 / 4,274 |
| BN | Stock / graph | 24.703 / 24.620 | 20.23 | 11,304 | 2,656 / 3,718 |
| BN | Packed / graph | 24.084 / 24.011 | 20.75 | 11,303 | 2,658 / 3,618 |
| Print | Stock / dynamic | 3.822 / 3.837 | 33.42 | 2,521 | 2,175 / 2,420 |
| Print | Packed / dynamic | 3.742 / 3.739 | 34.22 | 2,521 | 2,175 / 2,420 |
| Print | Stock / graph | 3.057 / 3.033 | 42.03 | 2,521 | 2,335 / 2,692 |
| Print | Packed / graph | 2.969 / 2.968 | 43.12 | 2,521 | 2,335 / 2,692 |

Throughput ratios below give sweep 1 / sweep 2 / pooled. A matched
comparison requires all four prediction files to be identical. The files
do not include logits or generated token IDs.

| Change | BN | Print | Output matched |
| --- | ---: | ---: | --- |
| Pack vision, dynamic decoder | 1.052 / 1.017 / 1.035 | 1.021 / 1.026 / 1.024 | No |
| Pack vision, graph decoder | 1.026 / 1.025 / 1.026 | 1.029 / 1.022 / 1.026 | No |
| Enable graph, stock vision | 1.253 / 1.219 / 1.236 | 1.250 / 1.265 / 1.258 | Yes |
| Enable graph, packed vision | 1.221 / 1.229 / 1.225 | 1.260 / 1.260 / 1.260 | Yes |

All five changed lines also changed generated token counts. No batch
changed its longest decode length. After prefill each sweep used 1,785
BN and 272 print decode steps per mode. Including first-batch warm-up,
each graph run recorded eight captures and 1,801 replays on BN or one
capture and 304 replays on print. The graph comparison also switches
cache strategy. Two sweeps cannot establish a timing interval.

## Feature audit and reproduction

The separate BF16 audit found changed projections on 189/499 BN images
and 128/128 print images. Changed bit patterns accounted for 18.635%
and 87.691% of projected values respectively. Minimum image cosine
similarities were 0.99737 and 0.99741. Stock and packed projection
times were 10.515 and 10.463 seconds on BN, 0.987 and 0.899 on print.
Every changed reading was among the images with a changed projection
in this separate process. That association cannot identify the cause.
All 627 one-image perturbations changed only the intended projection
in their batches. This tests a single perturbation on fixed inputs.

The [runner](../scripts/bench_ocr_varlen.py) at `afcfcd6` uses the
private Torch operator `aten::_flash_attention_forward` on Torch
2.8.0+cu128 and Transformers 5.14.1. The [stock runner](../scripts/bench_ocr.py)
is pinned at `5ea3074`, the [graph decoder](../scripts/bench_ocr_graph.py)
at `e6eef72`, and the [scorer](../eval/ocr_varlen.py) at `e80e419`.
Snapshots are v1 `89dff80b34cb7c70e914d75deb67d3ab414a3c02` and printed
base `1429249a4aff1455812af052e58701cf2462684c`.

Nineteen CPU tests passed. Replay reproduced the private report SHA-256
`5311bdb09717c76814efe504a7c4cefab189fe876e33434a8d24efc29a849b5f`.
An independent check verified the smoke records and full audits,
5,016 measured image visits across 568 batches, prediction comparisons,
resampling, timing and allocator figures. No model weights or device
execution were needed for the recount. This evidence supports offline
benchmarking only.
