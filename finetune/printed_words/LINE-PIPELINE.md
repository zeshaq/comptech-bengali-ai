# One-batch CPU lookahead for printed OCR

[line_pipeline.py](line_pipeline.py) is an offline timing experiment.
Keep the checked blind manifest, original ordered batches of 32 including
the final short batch, model, precision, CUDA settings, observer and line
factory fixed within each comparison. Use the same reserved device and
fresh network-disabled processes. Preserve the [original collector](OBSERVATIONS.md)
and record a distinct experimental summary.

* `serial` performs ordinary loading and observation on the caller thread.
* `prefetch` uses one CPU worker to verify PNG bytes, decode and construct
  the next batch of lines while the caller observes the current one.
* `contexts` also materializes each line's cut views and ratios on that
  worker. The proxy delegates region extraction and word cropping to the
  original line. No model, hook or CUDA operation runs on the worker.

Pass a pure CPU function of the input pixels, such as `ink.Line.observe`
or `adaptive_ink.AdaptiveLine.observe`. Each line must own stable data and
produce deterministic, independent views. The caller owns all paths,
hardware checks, checkpoint validation, warm-up and synchronization
before timing. For example, after the unchanged warm-up use

```python
rows, profile = line_pipeline.collect(
    folder, items, model, device, line_factory=factory,
    observe=observe_confidence.observe, synchronize=torch.cuda.synchronize,
    mode=mode, batch=32,
)
projection = observe_confidence.write_observations(path, rows)
```

Include `profile` and the observation and projection hashes in the private
run summary. Independently bind all code including the factory, the
manifest and checkpoint, run settings, device and CUDA allocator peaks.
The order digest uses the collector's canonical JSONL encoding of
`dict(batch=batch, items=items)`. Only the current and next prepared
batches are live. Completed observations remain in order in memory.
A failure cancels pending work where possible and joins the worker.

Wall time includes thread startup, first fill, every image read and
digest check, CPU preparation, observation, ordered row assembly,
per-batch synchronization and pool shutdown. The first and last
`batch_seconds` include fill and teardown respectively. These intervals
measure completion cadence. They exclude initial manifest and bundle
checks, model load, warm-up and file serialization. `wait_seconds` includes
the initial fill. Producer wall time in `prepare_seconds` can overlap
`observe_seconds`, so do not add them. Linux RSS values are process
high-water marks, including initialization.

On the scoring machine call `line_pipeline.verify(serial_path, candidate_path, items)`
with two independent private observation files. It requires identical bytes
and ordered identities and recomputes both collector hashes, including
empty readings, boxes, CTC scores and rejected cut logits. Compare the
returned hashes and counts against both trusted run summaries. Keep
factory-specific geometry checks separate. Abort the speed comparison on
any discrepancy.

Use the same development images in forward and reverse mode order and
report full wall throughput, wait, memory and per-run variation. Reduced
wait alone can hide extra contention. On 193 invented crops the synthetic
CPU-only observer in [the tests](test_line_pipeline.py) gave byte-identical
outputs by factory across modes but slower wall time with lookahead.
A GPU comparison remains necessary. No service or confidence change follows.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python3 -B -m unittest discover \
  -s finetune/printed_words -p test_line_pipeline.py -v
```

## Paired GPU comparison

[benchmark_lines.py](benchmark_lines.py) measures the robust foreground
and narrow-space head on all 3,456 development crops. The existing
development run fixes 79,221 candidate gaps and 16,001 emitted regions.
Every new run must reproduce its full observation bytes, including CTC
scores and all cut logits. Use a fresh lab process per run and record
the six printed hashes on the trusted host. Compare with the transferred
summaries before interpreting the pooled speed. One example invocation
and the final CPU check follow.

```sh
python3 -B benchmark_lines.py run --model "$SYLLABLE_27" --weights "$NARROW" \
  --input "$DEV" --out "$NEW" --mode serial
python3 -B benchmark_lines.py verify "$DEV" "$REFERENCE" \
  "$SERIAL_A" "$PREFETCH_A" "$CONTEXTS_A" "$CONTEXTS_B" "$PREFETCH_B" "$SERIAL_B"
```

Use the unchanged observer from the [boundary study](../../results/PRINTED-BOUNDARIES.md).
This is a throughput measurement on a fixed development workload.
A different number of emitted words changes the work per image.

## L40S measurements · 17 December 2026

The forward order was serial → prefetch → contexts. The second pass
reversed that order. The primary measurement is total lines divided by
elapsed wall time over the two runs per mode. Report the two observations
separately to show run variation. All per-batch figures include time
waiting for the next batch, with 108 batches per pass.

| Mode | Seconds A / B | Lines/s A / B | Pooled lines/s | Median ms A / B | p95 ms A / B | Wait s A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 9.81 / 9.70 | 352.2 / 356.2 | 354.2 | 88.9 / 88.0 | 104.5 / 102.8 | 5.05 / 4.97 |
| Prefetch | 6.74 / 6.94 | 512.4 / 498.1 | 505.2 | 60.4 / 61.7 | 83.4 / 87.4 | 0.32 / 0.30 |
| Contexts | 7.55 / 7.60 | 457.9 / 455.0 | 456.4 | 67.9 / 67.9 | 88.2 / 88.8 | 3.30 / 3.27 |

**One image batch ahead improved throughput 42.6%** with the same
409.30 MiB GPU allocation peak and 1,976 MiB reserved in every run.
Maximum process RSS was 1,251 MiB for serial, 1,264 MiB for prefetch
and 1,273 MiB for contexts. Preparing gap views in the worker increased
time waiting on it. Every observation byte matched the independently
scored reference, including empty readings and all 79,221 cut logits
per run. Use prefetch for the [line context comparison](../../results/PRINTED-LINE-CONTEXT.md).
Keep serial as the reference. This is one workload, batch size and host.
The timing is completion cadence, with model loading and file writing
excluded. It does not measure a request through Reader or Gateway.

Observer and check at `0beec05`. Baseline observation SHA-256
`c3a90cfe9748bb0e64148227ae73bab06bc9f1afc3e806714182e6e95cb79449`.
Six-run verification report SHA-256
`5c7880f158bb7cff4fbaa6dfe716be8dce630c0c7a516d58b7c1ea5f3892cd57`.
