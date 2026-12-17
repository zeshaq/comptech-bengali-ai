# Greedy token generation inside a CUDA graph

**Checking completion after every generated token gave the highest
measured rate on both development panels.** Relative to graphing only
the forward pass, the full greedy step improved throughput by 0.82% on
handwriting and 3.00% on print. Checking only every eighth token slowed
both down. All runs had identical returned token digests and prediction
bytes within each panel. Retain the existing graph as a control. The
small difference on handwriting warrants another comparison before
adopting the extra decoder code.

## What stayed the same

The [protocol](../docs/OCR-GREEDY.md) ran a fresh process for each
condition on the same L40S. All used the same BF16 weights, inputs,
stock vision attention, static cache allocation rule, greedy selection,
256-token limit and original order. The control captured just the
forward pass. The alternative also captured token selection, padding,
position and mask updates, and completion. Poll interval 1 checks after
every step. Intervals 4 and 8 can issue redundant steps after completion.

Each panel used four processes in the order shown and four in reverse.
The first five-line smoke pair was separate. Independent CPU checks
verified each host receipt and compared prediction files with the
[earlier stock graph](OCR-VARLEN.md). The new traces also matched
every ordered visible token digest, including post-EOS padding,
the repeated warmup batch, all 63 handwriting batches and all eight
print batches. No empty responses or capped rows. These tests cannot
establish equivalence on other prompts, batch orders or devices.

| Snapshot and inputs | Exact lines | Grapheme edits | Word edits | Correct digit values | Correct digits including script |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1, 499 BN lines, batch 8 | 311 | 488/11,850 | 285/3,043 | 24/28 | 23/28 |
| Base, 128 printed lines, batch 16 | 113 | 17/2,596 | 15/640 | 115/128 | 115/128 |

These are the same development inputs and scoring rules as the stock
vision comparison. Repeated measurements do not add new references.
Both checkpoints are evaluation-only. Neither produces the required
Reader word evidence.

## Time and memory

Time begins with the images of each measured batch and ends after
decoding. Rates divide both runs’ useful work by their summed batch
seconds, excluding model loading, one warmup and final serialization.
Generation is the sum for both runs. The GPU sampled free memory and
power approximately every 200 ms over each measured interval, including
writes between batches. Peak allocated and reserved memory are PyTorch
measurements. Other host work can affect timing.

| Panel | Step | Forward / reverse s | Generation s | Lines/s | Useful tokens/s | Peak allocated / reserved MiB | Minimum free MiB | Sample mean W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BN | Control | 24.407 / 24.600 | 44.642 | 20.36 | 461.33 | 2,656 / 3,718 | 41,190 | 247.7 |
| BN | Greedy 1 | 24.099 / 24.511 | 43.919 | 20.53 | 465.09 | 2,689 / 3,830 | 41,078 | 249.4 |
| BN | Greedy 4 | 24.451 / 24.379 | 44.459 | 20.44 | 463.00 | 2,689 / 3,830 | 41,078 | 254.9 |
| BN | Greedy 8 | 25.128 / 25.027 | 45.781 | 19.90 | 450.77 | 2,689 / 3,830 | 41,078 | 255.8 |
| Print | Control | 3.049 / 3.052 | 5.580 | 41.96 | 826.39 | 2,335 / 2,692 | 42,216 | 229.3 |
| Print | Greedy 1 | 2.967 / 2.957 | 5.414 | 43.22 | 851.20 | 2,332 / 2,692 | 42,216 | 236.5 |
| Print | Greedy 4 | 3.051 / 3.059 | 5.588 | 41.90 | 825.14 | 2,332 / 2,692 | 42,216 | 229.5 |
| Print | Greedy 8 | 3.230 / 3.236 | 5.928 | 39.60 | 779.84 | 2,332 / 2,692 | 42,216 | 252.4 |

For Greedy 1 the two handwriting improvements were 1.28% and 0.36%.
Batch p95 rose from 605/613 ms to 606/638 ms. Generation took 0.72
seconds less in total but the rest took 0.33 seconds more. In print,
the gains were 2.76% and 3.24%. Batch p95 fell from 385/387 ms to
376/374 ms. With eight batches per print run the nearest-rank p95
is the maximum. Two sweeps give little information about run-to-run
variation. No concurrent latency or service measurement was attempted.

## Extra work after the final answer

These counts are per run, excluding warmup. In a batch, shorter
answers already require padding while the longest one completes. The
second set of extra slots arises only when a late poll issues more
steps after **all** answers have ended. Those slots never enter the
returned sequence.

| Panel | Poll | Useful tokens | Ordinary padding | Completion checks | Redundant steps | Extra slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BN | 1 | 11,304 | 3,350 | 1,848 | 0 | 0 |
| BN | 4 | 11,304 | 3,350 | 531 | 87 | 681 |
| BN | 8 | 11,304 | 3,350 | 316 | 239 | 1,877 |
| Print | 1 | 2,521 | 1,959 | 280 | 0 | 0 |
| Print | 4 | 2,521 | 1,959 | 80 | 16 | 256 |
| Print | 8 | 2,521 | 1,959 | 48 | 48 | 768 |

The control has the same work counts as interval 1. Both execute
1,771 measured graph replays and seven captures per BN run. Print
reuses the warmup graph for 272 replays. Interpolating the sampled
power at the two endpoints and integrating by trapezoids gave about
12.17 J per handwriting line for both control and Greedy 1. Print
was 5.50 versus 5.49 J. Using each in-window sample mean times the
window length reversed both small differences. There were only 14–16
samples per print run and 121–126 per BN run. No energy saving is
established. These figures cover the card, without idle subtraction.

## Reproduction record

Use the [locked runner and verifier](../docs/OCR-GREEDY.md) at
`c96261e` and `d89968e` respectively with PyTorch 2.8.0+cu128,
Transformers 5.14.1 and driver 580.196.07. Preserve the snapshots,
inputs and full private traces. For rollback exit the process and
use the existing stock graph or the original dynamic benchmark.

| Record | SHA-256 |
| --- | --- |
| Runner | `941619460df9ab472798b0f02fc1f25ade5ff8c5593d6e549cc7eb1bb1602b4c` |
| BN predictions | `15b9636dc025ddb4726cb13bc2609403dd9a06bcf642037f5c2fb69d2f8befef` |
| BN ordered warmup and batch ID digests | `1b853491c39c381a1190ac42312fa552f51238a3fed772aaf20c980efba0bce1` |
| Print predictions | `c7bcaa38d2a2edfd342435e797673bae0cbf1ce93e2ca7fcd6c0bb32e0e2333b` |
| Print ordered warmup and batch ID digests | `fbbcfa66a1cfb13d2bbc8bcf1d786fa349005ed692dc8bcb8f46a94ccd660336` |
| Smoke report | `d2c1a9c40bbcf5d050b02ed633a79133758c19af10fcb8f364e96f07d9226ad1` |
| Full verifier output | `99827d35e902202e079f321d0a746358592ee2183427768e8693b97db0f94f58` |
