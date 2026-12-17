# Measuring a four-slot host queue

Follow the [paired experiment](RING87.md) and the
[original data restrictions](DATA.md). The runner at `dd09909` and
the [CPU audit](../../eval/ring87_verify.py) at `1174bb6` run in separate
environments. Keep the host allocation, model files and event logs
private. This measurement uses only the existing study 61 development
workload and its [reference](../../eval/combined77_anchor.py).

| Input | SHA-256 |
| --- | --- |
| Prior reference | `ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7` |
| GPU runner | `305886dfceb0b6e4889578b86c74bfe6db0aa10aacd40f4c415de3affd4b0332` |
| GPU code list | `30da7836265ba9dac74d874b508c9b6a743ee8d461ff9a01b5d1d7bc5a1b49bd` |
| CPU decoder list | `c6be98ac96c6c6bad29c7020d3ed108705451e10d9ed74cc4c28c8e02081bfee` |
| Launch package | `c1b8240ad11cff9583d487d26f785de00812ccb112ca03cc805c501c5ed19e31` |

## GPU process

Reserve one L40S for the entire series. Run the original image at
`417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385`
with networking off, 18 GiB host memory, eight CPU quota, one Torch
thread, one thread each for BLAS, MKL and OpenMP, and four CPU decoder
workers. Keep `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `HF_HUB_OFFLINE=1`.
Mount inputs, the existing CPU binary and the three model states
read-only. Only the fit hash inventory, lengths and targets are
needed to rebuild the fixed character prior.

Use fresh containers in order of pair 1 to 8 and position 1 to 2.
The runner selects the mode. Hold the exclusive device lock, require
an idle device before and after each container, and preserve all
diagnostics. Each process uses a separate empty output directory.

```sh
python -B -u /code/bench_ring87.py --states /states --fit /fit --blind /blind \
  --lock /control/models.lock --pin "$LOCK" --gold /control/gold.json \
  --pair "$PAIR" --position "$POSITION" --out /out/run
```

## Workstation audit

Use `LAB/ring87/output/pair-01-1/` through `pair-08-2/`. Record the
SHA-256 for each process in chronological order, with relative paths
from the output directory. Within each process list `run/summary.json`,
`opening`, `closing`, `run.log` and `inventory` in that order. Opening
and closing record UTC, the device identity and free MiB. Copy the
list to `LAB/ring87/host.sha256` and verify the transfer before audit.
Run with one BLAS, MKL and OpenMP thread each.

```sh
python -B -m eval.ring87_verify "$LAB" --host "$HOST"
```

The verifier walks the exact event order. In Full, 24 submissions
precede the first wait. In Four, each submission from the fifth
onward must follow completion of the owner's CPU decoding. Within
each measured pass count 24 completion gaps, starting the first at
the beginning of submission. Pool these 960 gaps per arm and use
nearest rank for p95. Compute timing medians separately by phase.
Ratio comparisons use exact fractions of the recorded durations,
including each order's threshold. Include startup, all engine
snapshots and the container boundary samples in the free-memory
check. Report the timed engine samples separately.
