# Offline variable-length vision attention

This is a research benchmark for the two pinned OCR snapshots. Follow
[model operations](MODEL-OPERATIONS.md) and [the benchmark runbook](OCR-BENCH.md)
for device reservations, offline isolation, inputs and licence restrictions.
Keep audit files, run metadata and predictions private. There is no new
dependency, training, model release or service here.

## Experiment

The installed Transformers 5.14.1 vision encoder makes 27 × batch size
SDPA calls. The experiment attempts 27 native PyTorch
`aten::_flash_attention_forward` calls per batch, one in each vision block.
Each call reads the existing BF16 Q/K/V tensors after the original rotary
transform. The layout is [total patches, 16 heads, 72 channels] with
strides (1152, 72, 1). Both int32 boundary arguments use the same fresh
CUDA tensor of cumulative patch counts in input order. Each still image
contributes height × width patches with even grid dimensions. Both maximum
lengths use the longest image. Attention is noncausal with zero dropout and
the original scale. The layer projections, 2 × 2 spatial merger, prompt,
text attention and stopping rules stay intact.

Only instance methods on the loaded, frozen vision blocks are temporarily
replaced. Unsupported software, mismatched sources or configuration, a
missing native CUDA kernel, a changed schema, an unexpected tensor layout,
out-of-order blocks and incomplete calls fail the run. The checks target
one L40S with Torch 2.8.0+cu128. Only a lab audit can establish whether
this private Torch operator works for these shapes on the pinned build.

## Run sequence

Stage `bench_ocr_varlen.py`, `bench_ocr.py` and `bench_ocr_graph.py` together
from one reviewed commit. Use a fresh private output root. Inside the same
offline environment as the stock runner, after checking headroom, smoke
test five rows at batch size two to include a singleton tail. Include
different patch counts in a pair when possible.

```bash
set -euo pipefail
umask 077
common=(--lab "$LAB" --model v1 --input "$INPUT" --batch-size 2 --limit 5)
python3 -B "$CODE/bench_ocr_varlen.py" "${common[@]}" --audit --out "$OUT/check"
```

Review the audit and separately record its SHA-256 in `AUDIT_SHA`. Then run
the two decode strategies separately in fresh processes.

```bash
approved=(--audit-file "$OUT/check/audit.json" --audit-sha "$AUDIT_SHA")
python3 -B "$CODE/bench_ocr_varlen.py" "${common[@]}" "${approved[@]}" --out "$OUT/dynamic"
python3 -B "$CODE/bench_ocr_varlen.py" "${common[@]}" "${approved[@]}" --graph --out "$OUT/graph"
```

For a full comparison remove `--limit 5` and start with a new audit. The
digest binds the ordered input including image checksums, limit, model,
batch size, software, source hashes and GPU UUID. Both strategies can use
the same audit. The graph option captures only the existing one-token
static-cache decode. Benchmark time includes the encoder layout checks.

## How to interpret the evidence

* The audit warms both paths, alternates order across batches and records
  synchronized image-feature projection times. Per image, it compares
  finite BF16 outputs after the projector, counting changed bit patterns
  including signed zero, maximum absolute error, RMS error and cosine
  similarity. The overall changed fraction and RMS weight every value
  equally. Nonzero numerical differences can pass and require review.
* Within each multi-image batch the audit changes one image at a time
  on a copy of the normalized patches using `0.125 - pixel`. Its projected
  features must change. Every other image must be bitwise identical.
  Singleton tails still receive ordinary stock and packed comparisons.
  If the first batch is a singleton, a separate duplicated pair tests
  both directions. This screens for leakage under one specific perturbation.
  It cannot establish isolation for all inputs.
* Audit elapsed time includes model loading, warmups, comparisons and
  probes. It is recorded separately from both projection times and OCR
  latency. In the benchmark summary `vision_attention` names the effective
  kernel and `vision_varlen` records the configured backend, audit digest,
  versions, metrics and counts including one warmup batch.
* Compare each strategy against its own matching stock run at identical
  order and batch boundaries. Check ordered raw and stripped text, prompt
  and output token counts, blanks, caps and quality before interpreting
  throughput, latency or memory headroom. Report changed outputs separately.
  A successful audit alone establishes neither greedy parity nor speedup.

Run CPU tests with NumPy available via
`python3 -B -m unittest discover -s scripts -p 'test_bench_ocr_varlen.py'`.
Dispatch tests use stand-ins and never execute a CUDA kernel.

## Development comparison protocol

Use runner `afcfcd6`, which permits the null video placeholder forwarded
during still-image generation, and only the `varlen43b-` runs. The
scorer binds the five-image smoke audit by SHA-256 and checks its runtime
and GPU against both complete audits. Use the original anonymous order
of all 499 verified BN-HTRd development lines with v1 and batch size 8
(including the final three lines), and all 128 printed development images
with base and batch size 16. Use the same reserved L40S throughout.
Measure each split in two separate sweeps of fresh processes.

| Mode | Vision | Decoder |
| --- | --- | --- |
| dynamic | Stock | Dynamic |
| fused | Packed | Dynamic |
| graph | Stock | Existing graph |
| fgraph | Packed | Existing graph |

Use the table order for sweep 1 and its reverse for sweep 2. Validate
order within each split independently. Under `$RESULTS`, name audits
`varlen43b-{bn,print}-audit`, the smoke `varlen43b-smoke-audit`, and
runs `varlen43b-{bn,print}-{1,2}-{mode}`. Score locally with no model
loaded. Use `--audit-only` to check both full audits before scoring.

```sh
python3 -B eval/ocr_varlen.py "$VERIFIED_BN/val" "$PRINT_DEV" "$RESULTS" --audit-only
python3 -B eval/ocr_varlen.py "$VERIFIED_BN/val" "$PRINT_DEV" "$RESULTS"
```

Compare fused against dynamic and fgraph against graph within sweep.
Also compare graph against dynamic and fgraph against fused to check
whether the decoder changes observed answers. Report repeat differences
within mode. Include every line. Preserve decimal scripts and leading
zeroes. Score BN using `hw_score.hn` and print using `gcer.norm`, with
grapheme and whitespace-word edits, exact gains and losses, changes to
raw, stripped and normalized text, output lengths, caps, blanks and
decimal sequences. Compare decimal values digit by digit and count
script-only changes separately. Use raw text for the digit checks to
retain evidence the handwriting normalizer might remove. In the two
same-decoder comparisons, also count output changes by whether that
image's audited BF16 projection changed. This is a descriptive
cross-tabulation since the feature audit runs in its own process.
Decode lengths on other images can also change the number of padded
generation steps in a shared batch. This comparison cannot isolate a
causal effect of an individual image's feature changes.

Treat repeat predictions as repeated measurements of the same examples.
For each within-sweep quality comparison, calculate paired percentile
ranges for the change in aggregate GER, WER and exact percentage.
Resample complete clusters with replacement and recompute the denominators
in every draw. Enumerate all 256 draws of four BN writer folders and
report the range after omitting each folder in turn. For print take
10,000 seeded draws of 32 reference strings, keeping each string's
four renderings together. Use nearest ranks at 2.5% and 97.5%. These
ranges describe sensitivity within the development inputs. Four folders
and four repeating print templates offer little support for broader
inference. Equal results on the observed examples cannot prove equivalence.

Pool throughput as total measured images divided by total wall seconds.
Report individual sweep ratios and token/decode workload even if text
changes. Call a speed ratio output-matched only when all four prediction
files in the two-arm comparison are byte-identical. Two sweeps cannot
establish a timing confidence interval. Record allocator peaks separately
from device headroom. Keep diagnostics offline and exclude all development
references, images and predictions from the repository.

The CPU scorer pins the revised smoke and both full audits, checks each
image's prompt count against its projected length plus the common prompt
overhead, and reconstructs graph captures and replays including warmup.
Run its synthetic tests with
`python3 -B -m unittest discover -s eval -p 'test_ocr_varlen.py'`.
