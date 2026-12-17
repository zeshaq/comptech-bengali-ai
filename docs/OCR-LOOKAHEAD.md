# CPU lookahead with unchanged greedy decoding

Measure whether one CPU preparation job can overlap GPU generation on
the same ordered batches. Keep the original images, CPU processor, RGB
conversion, left padding, positions, BF16 kernels and static cache. Use
the [greedy decoder with interval 1](OCR-GREEDY.md) in both arms. No
prompt, weight, grouping or service change is part of this study.

## Schedule and controls

Use the [offline L40S procedure](OCR-BENCH.md). Put the following four
scripts together in the private code mount.

* `bench_ocr.py` and `bench_ocr_graph.py` as pinned for the greedy study
* `bench_ocr_greedy.py` from `c96261e`
* `bench_ocr_lookahead.py`

Run the synthetic CPU tests with the installed Torch wheel. Start each
measurement in a fresh process on the same reserved GPU with a fresh
output path. Smoke first on the first five v1 BN development lines at
batch four. Repeat using `--strategy lookahead`.

```bash
python -B -m unittest discover -s scripts -p test_bench_ocr_lookahead.py
/deps/env/bin/python -B /bench/bench_ocr_lookahead.py --lab /lab \
  --input /input --out /out/run --model v1 --batch-size 4 --limit 5 --strategy serial
```

Remove `--limit` for both full panels. Use the 499 verified development
lines in original order with v1 and batch eight, and 128 printed
development lines with base and batch 16. Keep the three-line BN tail.
Each panel has six pairs on the same GPU. Odd pairs run serial then
lookahead, even pairs reverse that order. Pair 1 alone runs in smoke.

Every process uses one persistent CPU worker to open images, assemble
the chat template and calculate prompt lengths. A single owner thread
handles device work and text decoding. Serial requests a new preparation
only after the preceding answers have been decoded. Lookahead submits
one future for the next batch immediately before transferring the current
one. It waits for that future before using the same processor for text
decoding. Thus the two threads never call the tokenizer concurrently.
A failed job aborts the process. No batch is dropped or substituted.
Both arms warm up on exactly the first batch. Neither prepares any
measured item in advance of the measured window.

## Parity and timing

The new runner records the same generated ID evidence, cache and
replay counts as the greedy study. It also binds every batch's CPU
tensors before transfer. For each key in sorted order, append a compact
JSON array of the name, dtype, shape, strides and byte count, a newline,
then the logical contiguous bytes to a SHA-256 hash. Tensor hashing
runs on the owner thread while no future or device work is outstanding.
It therefore cannot create an artificial overlap advantage.

Require identical ordered CPU tensor digests across both arms, matched
warmup and first measured inputs, identical prediction files and exact
padded output ID digests across all 12 runs on a panel and both original
greedy interval-1 controls. The original controls lack CPU tensor hashes.
For smoke compare outputs with both earlier smoke runs. Any parity
failure precludes a throughput recommendation. Keep individual records
and measurements outside Git.

**Primary throughput** divides total measured images by summed elapsed
wall seconds for each arm and panel. Report all paired ratios, their
range and median, and both launch orders. The primary clock runs from
just before the first preparation submission to completion of the final
text decode. It includes pipeline fill, host waits, verification hashing,
transfers, generation and drain. Training or loading, warmup, token ID
hashing and output serialization are outside this window. The second
timing subtracts the serialized input hashing only as a diagnostic.
The serial arm with this same timer is the throughput control.

Each `batches.jsonl` duration is an increment on this clock from the
previous completed decode or the start of measurement. Never add the
worker time to these increments. The same clock boundaries in UTC and
monotonic time are in `summary.greedy_experiment`. The
`lookahead_experiment` section includes per-batch timing in seconds and
stage totals, medians and nearest-rank p95. Track the following separately.

* `prepare` measures the worker. `prep_start` and `prep_end` are
  relative to the start of the sweep or the separate warmup.
* `ready_wait` includes preparation required before this batch and
  loop overhead. `hash` covers the idle digest. `submit` covers the
  optional next-job submission.
* `h2d`, `generate` and `d2h` cover transfer to the GPU, synchronized
  generation and collection of IDs on the host. `next_wait` covers
  any remaining preparation wait and handoff. `decode` covers conversion
  from token IDs to text.
* `overlap` and `generation_overlap` intersect the next preparation
  interval with the current transfer-through-collection interval and
  generation interval respectively. They describe overlapping wall time,
  which need not translate to equal savings.
* Fill ends when the first input is available for verification. Drain
  starts at verification of the last prepared batch and ends with the
  final text decode.

## Offline verification

Keep the same five-file private layout, UTF-8 transfer receipts and
UTC GPU telemetry as in [the greedy verification](OCR-GREEDY.md#independent-cpu-replay).
For these runs the folder pattern is
`ahead53-PANEL-PAIR-STRATEGY` under the same results root. Use
`smoke`, `bn` or `print`, a pair number from 1 through 6, then
`serial` or `lookahead`. Keep the previous greedy controls in place.

```bash
python3 -B -m unittest discover -s eval -p test_ocr_lookahead.py
python3 -B eval/ocr_lookahead.py "$RESULTS" --bn "$BN_VAL" --smoke
python3 -B eval/ocr_lookahead.py "$RESULTS" --bn "$BN_VAL" --print "$PRINT_DEV"
```

The verifier pins both preceding controls per panel and reconstructs
cache, token and timing counts for every new process. For each job it
checks that the preparation interval fits after the previous hash and
before processor reuse, or within the current serial wait. It derives
actual overlap by intersecting worker and owner intervals. The timing
summary uses the measured wall on each run. A paired ratio is serial
time divided by lookahead time. The pooled ratio divides sums over the
same six pairs. Higher than one favors lookahead. Only full panels with
`all_exact` true receive ratios. Interpret hash-adjusted and generation
ratios separately from inclusive throughput.
