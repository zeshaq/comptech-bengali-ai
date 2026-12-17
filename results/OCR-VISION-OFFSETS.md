# Host-side image boundaries for OCR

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
  bytes before analyzing timing. Compare the digest of every batch
  across the two audits. Both use one warmup per mode. These times
  cover only the vision forward pass with inputs on device.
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
Use the stage names in `MODES` with prefixes `1-` and `2-` for the two
sweeps, each containing the runner's three output files.

```sh
python3 -B eval/ocr_offsets.py "$VERIFIED_BN/val" bn "$BN_RUNS" --audit-only
python3 -B eval/ocr_offsets.py "$VERIFIED_BN/val" bn "$BN_RUNS"
python3 -B eval/ocr_offsets.py "$PRINT_DEV" print "$PRINT_RUNS"
```
