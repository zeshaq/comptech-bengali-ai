# Bounding host memory while reading handwritten lines

The [two-stream benchmark](../../results/STREAMS84.md) allocated
268,285,440 bytes of pinned host inputs and outputs to process 702
prepared lines. A longer queue would need proportionally more staging
space. This test asks whether four reusable slots can keep comparable
speed and output identity. It covers a repeated offline workload on
one L40S. Report the allocation separately from peak process memory,
Torch cache, ordinary source arrays, model weights and GPU storage.

## Fixed workload

Use exactly the [same study 84 runtime](STREAMS84.md), training-internal
[BN-HTRd data and attribution](DATA.md), three Both readers, archived
FP32 reference, six shapes per stream, two CUDA streams, 24 original
batches including tails and four-thread CPU decoder. No new images,
references, models, thresholds, serving routes or precision changes.
Verify the original states, CPU smoke result, prior and bounds on every
fresh process. Keep all derivatives private.

* **Full** has the original exact host slots for each of the 24 jobs.
  Submit all 24, then consume every completed batch in order.
* **Four** has four input and four output slots. Each can hold the
  largest batch, 32 images of width 1,024. Map job j to j modulo four.
  Submit up to four jobs before consuming. Only after checking and
  decoding the oldest batch may the caller reuse its pair of slots
  for the next unsent job. Copy only the actual batch area. Never
  pad, re-sort, recompute or discard an incomplete batch.

Each pass begins and ends with all work drained. Alternate the two
streams by job index in both timed arms. Keep independent input and
graph output buffers per stream and shape. A stream owns its graph
outputs until its device-to-host copy completes. Use an event per job
and wait in the original order before accessing its CPU output. Keep
no second in-memory archive of the logits. The verifier may retain a
hash state and the winning paths. Every event, lane, job index, slot
ownership change and transferred byte must be accounted for.

## Timing and parity

Use one process per arm per pair to avoid inheriting the other arm's
pinned memory cache. Run eight pairs, Full first in odd pairs and
Four first in even pairs. A process runs one eager pass on each stream,
captures all twelve shapes, warms the assigned graph schedule once,
then measures five passes of that schedule. Check every pass. A failed
run invalidates the comparison. Preserve the diagnostics.

Before each pass, clear device and host buffers, drain the device and
check precision. In both arms time from the first submission through
the last decoded raw paths and the final device drain. Charge both
arms for filling each issued host sink with a sentinel, copying the
original pageable data through its pinned slot, event waits, updating
the study 77 SHA-256 over shape, dtype and every FP32 byte of each
ready triple, and prefix beam search with the fixed prior.
Check against the sealed triple digest. Verify raw and logical winners,
malformed markers and the prior after timing. The incremental digest
is necessary before reusing a slot and replaces the earlier offline
logit audit inside this comparison. Do not compare these rates directly
with earlier ones that excluded that cost.

Record load, allocation, graph setup, clear, verification, submission,
wait, hash, CPU decode, drain and aggregate times. Report batch completion
cadence (median and p95), run medians, process peak RSS, actual pinned
slab capacities and bytes transferred, peak GPU allocation and reservation
and minimum sampled free GPU memory. Report startup separately. Use
the median time of five passes for each process. For each pair compute
Full time divided by Four time. Report all eight ratios, medians by
order, the overall median and its leave-one-pair-out range. Keep the
two arms' measurements separate. Do not infer page or request latency.

Prefer the bounded queue for further offline work only if every pass
matches, pinned staging payload falls by at least 70%, the median
speed ratio is at least 0.95 overall and in each order, and sampled
free GPU memory never drops below 32 GiB. These are engineering
criteria. The unbounded control remains available. No service change
or application use follows.
