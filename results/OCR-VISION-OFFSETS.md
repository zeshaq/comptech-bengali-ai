# Host-side image boundaries for OCR

**Result.** All 12 runs per set produced identical prediction files.
Moving offsets to the CPU increased pooled throughput with graph
decoding by 1.06% on handwriting and 3.53% on print. It reduced
throughput with dynamic decoding on both inputs.
[The two sweeps](#completed-gpu-comparison) show why the timing
changes need replication. Keep this option experimental.

## Development protocol · 17 December 2026

The pinned Transformers 5.14.1 implementation of PaddleOCR-VL runs
SDPA separately for each image. Each of its 27 vision blocks converts
the lengths derived from the same cumulative patch offsets to three
Python lists. When the lengths live on CUDA, each conversion can force
a wait for the GPU. The projector also reads grid sizes into Python
while splitting and reshaping features.

The optional [runner](../scripts/bench_ocr_offsets.py) compares two
changes with unmodified inference. First, supply the encoder with a
CPU vector of cumulative offsets from the same grid, calculated once
for each forward pass using the installed Transformers helper. Second,
also give the projector its own CPU copy of the grid. All learned
operations, attention kernels and rotary positions remain unchanged.
No image features persist between requests. Limit this experiment to
the [pinned environment](../docs/OCR-BENCH.md), a single GPU, one
worker, one model at a time and inference mode. The source digests of
the modeling file and vision helper are checked at startup.

* Use the printed base on the 128 [printed development](OCR-GPU-TRIALS.md)
  images at batch 16. Use handwriting v1 on all 499 verified
  [BN development](BN-GPU-SCHEDULING.md) lines, batch eight in original
  order with anonymous filenames. Retain the partial final batch.
* For each set run `--audit` twice in fresh containers, once with
  offsets alone and once with `--projector`. The audit alternates
  stock-first and candidate-first by batch. Check finite BF16 feature
  tensors after projection and require exact agreement of shapes and
  bytes before analyzing timing. Compare the cumulative digest of all
  ordered shapes and feature bytes across both audits. Both use one
  warmup per mode. These times cover only the vision forward pass with
  inputs on device.
* For each set run two inference sweeps, each configuration in its own
  fresh process. Sweep one uses dynamic control, offsets, offsets plus
  projector, [graph control](../scripts/bench_ocr_graph.py), graph with
  offsets and graph with both changes. Use reverse order in sweep two.
  Use the ordinary [dynamic runner](../scripts/bench_ocr.py) for dynamic
  control. Use `--strategy graph` on the graph control. Use the new
  runner with `--graph` for its graph combinations. Preserve `OCR:`,
  BF16, greedy decoding, seed 42 and a 256-token limit throughout.
* The [scorer](../eval/ocr_offsets.py) checks runtime, device, order,
  cache counters and patch totals including warmup. Throughput uses
  both measured passes combined and includes image loading, processing,
  generation and text decoding. Exclude container start, model load,
  snapshot checks and one warmup batch per run. Call a gain matched
  only if both prediction files and both controls for that cache are
  byte-identical. This checks decoded strings, lengths and stop status.
  The files do not contain all generated token IDs.
* Use the same reserved L40S for all trials of a given input. Record
  batch p95, PyTorch peak allocated and reserved memory, capped and empty
  outputs, digit changes and grapheme errors. These are offline batch
  timings. No request traffic, new weights or service changes are involved.
  Reopen the ordinary runner in a fresh process to roll back.

Keep the two audit outputs in `audit-offsets` and `audit-projector`.
Use the launcher and scorer from `d101b7a`. Inside the isolated, pinned
runtime, pass `--lab`, `--input`, `--out`, `--model` and `--batch-size`
to the indicated script under `scripts/`. Select `base` and 16 for the
printed manifest, or `v1` and 8 for the anonymous original-order BN
manifest. Run `bench_ocr_offsets.py --audit` without and with
`--projector` first. For full inference prefix each output directory
below with `1-` in the first sweep and `2-` in the reversed sweep.

| Directory suffix | Script | Additional flags |
| --- | --- | --- |
| `dynamic` | `bench_ocr.py` | None |
| `offsets` | `bench_ocr_offsets.py` | None |
| `projector` | `bench_ocr_offsets.py` | `--projector` |
| `graph` | `bench_ocr_graph.py` | `--strategy graph` |
| `graph-offsets` | `bench_ocr_offsets.py` | `--graph` |
| `graph-projector` | `bench_ocr_offsets.py` | `--graph --projector` |

Check each pair of audits on the scoring workstation before interpreting
the complete runs. Use the local BN references only for scoring.

```sh
python3 -B eval/ocr_offsets.py "$VERIFIED_BN/val" bn "$BN_RUNS" --audit-only
python3 -B eval/ocr_offsets.py "$PRINT_DEV" print "$PRINT_RUNS" --audit-only
python3 -B eval/ocr_offsets.py "$VERIFIED_BN/val" bn "$BN_RUNS"
python3 -B eval/ocr_offsets.py "$PRINT_DEV" print "$PRINT_RUNS"
```

## Completed GPU comparison

All 24 measured runs and the four feature audits reported the same
L40S device. The two sweeps ran in the prescribed order. The scorer
validated the input and runtime pins, patch totals, graph counters and
batch timings. Independent aggregate checks reproduced all rates and
speed ratios. They could not reconstruct individual tensors or token
sequences from those summaries.

### Projected features

All four audits passed the finite BF16 and byte-equality checks.
Both audits on each input produced the same cumulative feature digest.
Print used 82,488 patches across eight measured batches and 10,352 in
the first batch repeated for warmup. BN used 603,956 across 63 measured
batches and 9,100 in warmup. The final BN batch held three lines.

Each row compares two synchronized vision passes summed over one
input set. The stock control was timed again for the second audit.
Both changes include the encoder offsets. The second also copies the
grid for the projector.

| Input and change | Stock seconds | Candidate seconds | Time saved |
| --- | ---: | ---: | ---: |
| Print offsets | 0.9863 | 0.9752 | 1.13% |
| Print offsets + projector | 0.9936 | 0.9706 | 2.31% |
| BN offsets | 10.5352 | 10.4273 | 1.02% |
| BN offsets + projector | 10.5692 | 10.4213 | 1.40% |

### Recognition and timing

Within each set, the scorer found one prediction-file digest across
both sweeps, both cache strategies and all three vision variants.
There were no empty or capped outputs. Exact lines and grapheme edits
use the [print](../eval/score_ocr_lines.py) and
[handwriting](../eval/handwriting_schedule.py) rules. Digit errors
count lines with an altered decimal sequence among digit-bearing
references. A value error also changes the sequence after comparing
digits by value. No run introduced digits on a digit-free line.

| Input | Exact lines | Grapheme edits | Digit errors | Value errors | Output tokens per pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Print | 113/128 | 17/2,596 | 13/128 | 13 | 2,521 |
| BN | 311/499 | 488/11,850 | 5/28 | 4 | 11,304 |

Rates equal twice the image count divided by the sum of both measured
times. Changes compare throughput against the unmodified vision path
with the **same cache strategy**. Paired columns give sweep one / two.
The p95 uses the nearest rank within each run. With eight print
batches it is the slowest batch. With 63 BN batches it is the 60th
in ascending order.

| Input and mode | Seconds | Images/s | Pooled change | Change per sweep | Batch p95 seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Print `dynamic` | 3.822 / 3.851 | 33.361 | Control | — | 0.507 / 0.507 |
| Print `offsets` | 3.795 / 4.025 | 32.736 | −1.87% | +0.71% / −4.32% | 0.478 / 0.731 |
| Print `projector` | 3.896 / 5.152 | 28.295 | −15.19% | −1.89% / −25.24% | 0.490 / 1.852 |
| Print `graph` | 3.045 / 3.655 | 38.210 | Control | — | 0.386 / 0.976 |
| Print `graph-offsets` | 3.044 / 3.428 | 39.560 | +3.53% | +0.05% / +6.63% | 0.384 / 0.777 |
| Print `graph-projector` | 3.476 / 3.026 | 39.372 | +3.04% | −12.40% / +20.78% | 0.660 / 0.382 |
| BN `dynamic` | 30.272 / 30.662 | 16.378 | Control | — | 0.630 / 0.626 |
| BN `offsets` | 30.266 / 32.478 | 15.906 | −2.88% | +0.02% / −5.59% | 0.629 / 0.633 |
| BN `projector` | 30.237 / 31.989 | 16.038 | −2.08% | +0.12% / −4.15% | 0.633 / 0.650 |
| BN `graph` | 24.674 / 24.621 | 20.245 | Control | — | 0.609 / 0.612 |
| BN `graph-offsets` | 24.394 / 24.385 | 20.459 | +1.06% | +1.15% / +0.97% | 0.599 / 0.608 |
| BN `graph-projector` | 24.330 / 24.819 | 20.306 | +0.30% | +1.41% / −0.80% | 0.601 / 0.620 |

Both sweeps recorded the same memory peaks for each mode. Either
change reduced peak allocation by 512 bytes relative to its control
and left reserved memory unchanged.
The table shows the shared rounded values. PyTorch counters were
reset after warmup. They do not establish whole-device headroom
or the cost of concurrent workers.

| Input and cache | Peak allocated MiB | Peak reserved MiB |
| --- | ---: | ---: |
| Print dynamic | 2,174.7 | 2,420 |
| Print graph | 2,334.8 | 2,692 |
| BN dynamic | 2,500.2 | 4,274 |
| BN graph | 2,655.9 | 3,718 |

### Interpretation

Graph decoding alone raised pooled throughput over dynamic decoding
by 14.53% on print and 23.61% on BN. The additional offset change with
graph decoding saved 0.516 seconds across two BN passes. Only 0.291
seconds of that difference fell inside synchronized generation, which
includes the vision path. With the projector change too, generation
accounted for 0.018 of 0.146 seconds saved. Timing elsewhere in the
batch therefore matters at this scale.

Print was particularly variable. Graph with both changes went from
12.40% slower to 20.78% faster than its control between sweeps. The
second dynamic projector pass had one batch lasting 1.852 seconds.
The protocol keeps every batch. Two sweeps cannot isolate a stable
tail-latency effect.

**Decision.** Keep the original vision path as the control. Of the
two changes, encoder offsets alone with graph decoding warrant a
longer repeated timing check on BN. The projector added no pooled
throughput over encoder offsets alone on either graph workload.
These offline development results do not qualify a production path,
a Reader integration or a service latency target.
