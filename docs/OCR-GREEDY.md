# Greedy PaddleOCR decode on one CUDA graph

This offline trial asks how much time is spent between consecutive
one-token forwards. It uses the [isolated benchmark](OCR-BENCH.md)
and its two evaluation-only PaddleOCR snapshots. Use one worker, one
reserved L40S, local code and the frozen network-disabled environment.
There is no service, concurrent access or change to the weights. Keep
inputs, generated text, timing logs and individual traces private.

## What changes

The archived graph control replays only the model forward. Transformers
still prepares each token, extends the masks and positions, processes
logits and checks completion on the host at every step. The new runner
supplies a local Python callable to the installed generation API. It
retains prompt processing, static cache creation and reset, multimodal
positions, prefill and preparation of the first one-token input. The
callable rejects sampling, beams, logits processors, extra stopping
rules and a different cache layout.

For subsequent tokens one captured step performs the model forward,
FP32 argmax of the final logits, EOS tracking, PAD substitution and an
indexed output write. It increments all four position planes. The
first decode mask comes from Transformers, including left padding.
Before each forward, the step marks the current static KV write slot
visible. The cache itself advances that cursor. A replacement cache
discards the old graph. Two eager steps precede each new capture.
Static cache capacity starts at 512 and must hold the padded prompt
plus 255 decode steps.

Each prompt checks the first token immediately. With polling interval
`p`, submit up to `p` single-step launches before the next host check.
The first all-finished length stays latched on the GPU. Already finished
rows emit only PAD. No launch passes 256 generated tokens. The returned
tensor ends at the same first all-finished length or the cap. The cache
can hold up to `p − 1` additional unused steps until the next reset.
Polling at 1 isolates the graph change. Larger intervals trade fewer
host checks for possible wasted work.

## Reproduction

Stage the unchanged `scripts/bench_ocr.py` and
`scripts/bench_ocr_graph.py` alongside `scripts/bench_ocr_greedy.py`.
Run the synthetic tests first. The tensor test runs on CPU when the
existing Torch wheel is installed.

```bash
python -B -m unittest discover -s scripts -p test_bench_ocr_greedy.py -v
```

Use the existing [container procedure](OCR-BENCH.md#reproduction-on-the-lab-host)
with this entry point, a fresh process and a fresh output for each arm.

```bash
/deps/env/bin/python -B /bench/bench_ocr_greedy.py --lab /lab \
  --model v1 --input /input --out /out/run --batch-size 4 --limit 5 \
  --strategy greedy --poll 4
```

Pair with `--strategy graph` on the identical manifest and order.
Greedy supports 1, 2, 4 and 8, default 4. Check a singleton tail and
a prompt that increases cache capacity. Remove `--limit` for complete
development runs. Pair on snapshot, batch size, input digest, GPU and
software pins. Reverse arm order on repetition. The graph control is
the parity reference because a dynamic cache can change BF16 results.
Keep the original dynamic benchmark as the operational rollback.

Require byte-identical `predictions.jsonl` files **and** matching warmup
and ordered batch ID digests. Decoding may skip special tokens. A digest
is SHA-256 of the UTF-8 compact JSON array of generated integer rows
with no trailing newline. It includes visible post-EOS padding and
excludes prompts and hidden late-poll steps. Any mismatch fails parity.
Do not infer graph speed from runs without measured replays.

## Reading the trace

`summary.json` retains the benchmark fields and `decode_experiment`
totals including warmup. `greedy_experiment` adds source digests,
strategy, poll interval, `warmup`, ordered `batches` and a `measured`
sum excluding warmup. Each control batch uses one check per visible
step. Check these identities for each batch.

* `visible_steps` is the longest useful response including its first EOS
  or the full 256-token cap. `tokens` sums useful response lengths.
* `issued_steps = 1 + eager + replays` includes one prefill token and
  any additional all-PAD steps. Captures record operations. A first
  replay executes those steps and counts once.
* `pad_slots = n × visible_steps − tokens` counts ordinary staggered
  endings. `tail_steps = issued_steps − visible_steps` counts extra work
  after the last EOS. `tail_slots = n × tail_steps`.
* `completion_polls = 1 + ceil((visible_steps − 1) / p)` counts checks
  for generation completion. Setup and timing also synchronize.

Compare sums of synchronized batch seconds, generation seconds, useful
tokens per second, lines per second and peak memory separately. The
existing token transfer also supplies the ID digests. Hashing happens
after measurement. `start_utc` and `end_utc` bracket the measured
calls for external power logs. Monotonic `span_seconds` covers that
same span including writes between batches. It excludes loading,
warmup and final report serialization. Short answers, variation in
batch lengths and cache replacements can outweigh a faster steady step.

## Paired development schedule

Keep the original order within each of two independent panels.

| Panel | Model | Inputs | Batch | Measured batches | Final batch |
| --- | --- | ---: | ---: | ---: | ---: |
| Verified BN development | v1 | 499 | 8 | 63 | 3 |
| Printed lines development | base | 128 | 16 | 8 | 16 |

Each panel uses eight fresh processes on the same L40S. Run graph,
greedy 1, greedy 4 and greedy 8 in sweep 1, then greedy 8, greedy 4,
greedy 1 and graph in sweep 2. Repeat the same warmup convention.
Keep shortened smoke runs separate. No tuning on additional inputs.

The primary comparison within each panel is pooled useful throughput,
total measured lines divided by the sum of measured batch seconds
over the two runs of each arm. Report each sweep as well as pooled
generation time, useful token throughput, memory and extra work. Keep
the two panels separate. Compare power and headroom using samples
within the measured UTC windows. Sampled peaks may miss short spikes.
Do not attribute ordering, clock or temperature effects to the decoder.

**No speed recommendation without exact parity.** Require identical
prediction bytes and exact ordered padded token digests, including
warmup, across all eight processes per panel. Check source, model,
device, input and schedule identity before comparison. Report any
divergence and retain failed controls. A faster run alone does not
establish equivalence outside these development inputs.

## Independent CPU replay

Keep the transferred runs in `RESULTS/greedy51-PANEL-SWEEP-MODE/`
with panels `bn` and `print`, sweeps 1 and 2 and modes `graph`, `p1`,
`p4`, `p8`. The smoke pair is `smoke-1-graph` and `smoke-1-p4` under
the same prefix. Keep each adjacent `.hashes` transfer receipt in
`RESULTS`, in the order `predictions.jsonl`, `summary.json`,
`batches.jsonl`, `gpu.csv`, `inventory`. The last two files come from
the independent GPU monitor. Inventory uses the selected device's
standard `nvidia-smi` display. CSV uses 200 ms samples, UTC and no
header or units for timestamp, UUID, memory used, memory free, GPU
utilization and power draw in that order.

```bash
umask 077
python3 -B -m unittest discover -s eval -p test_ocr_greedy.py
python3 -B eval/ocr_greedy.py "$RESULTS" --bn "$BN_VAL" --smoke
python3 -B eval/ocr_greedy.py "$RESULTS" --bn "$BN_VAL" --print "$PRINT_DEV"
```

Use the verified full validation directory for `BN_VAL` and the original
printed line development directory for `PRINT_DEV`. The verifier rebuilds
the blind BN order locally, checks transfer receipts, both software and
model identities, the ordered schedule, timing totals and graph counts.
It reconstructs cache replacements and padded work from the batch
widths and individual lengths. It compares ID hashes produced by
the runner, since decoded text cannot reconstruct every token.

Each panel compares every process with its first graph control.
`all_exact` requires prediction byte equality and matching warmup and
ordered measured ID hashes. Ratios remain null on any divergence or
in the smoke check. A ratio above one indicates higher throughput
for the named arm versus its comparator. The verifier reports both
whole-run and measured-window memory. Power means average samples
within UTC windows, pooled by sample count. These device readings
include all work on the card and can smooth rapid changes. Inspect
sample counts and maximum gaps before interpreting them.
