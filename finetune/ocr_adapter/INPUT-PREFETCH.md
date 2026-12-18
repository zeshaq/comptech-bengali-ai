# OCR adapter training with one batch of CPU lookahead

The ordinary [trainer](train.py) keeps its original CLI and synchronous
input path. [train_inputs.py](train_inputs.py) opts into one of two
instrumented paths. Both use the same verified manifests, exact batches,
left padding, answer masks, optimizer, schedule, validation and adapter
writer. The seed and shuffle live in the original trainer.

* `serial` prepares each batch on the main thread.
* `prefetch` prepares the next batch on one worker while the main thread
  trains or validates the current batch. The worker reproduces the caller's
  PyTorch gradient and inference modes. Only the worker uses the processor
  during this loop. A phase boundary drains the stream before the next
  shuffle or validation set. The loader releases each CPU batch on use.
  No worker transfers tensors to the GPU or caches examples on disk.

## Verify inputs first

Use the [adapter procedure](README.md) and the isolated
[OCR environment](../../docs/OCR-BENCH.md). Mount a clean source archive
read-only at `/code`. Include `finetune/ocr_adapter`, `finetune/bps_integrity.py`,
`finetune/bn_integrity.py`, `scripts/bench_ocr.py`, the three evaluator
modules `eval/gcer.py`, `eval/hw_score.py`, `eval/score_ocr_lines.py` and
`eval/fonts` for tests. Generate the printed inputs on the workstation
with RAQM enabled if using `--fields`. Add the same mix flags at every
stage of a comparison. Use a fresh private output directory for
each command. Keep all model, image and manifest mounts read-only. Leave
all test sets and Reader material unmounted.

Run the following in a CPU-only container with networking disabled. Set
`OMP_NUM_THREADS=4`. The audit used a four-CPU quota, an 8 GiB memory
limit, `RAYON_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=1`.

```sh
/deps/env/bin/python -B -m unittest discover -s /code/finetune/ocr_adapter -v
/deps/env/bin/python -u /code/finetune/ocr_adapter/train_inputs.py \
    --mode audit --model base --rehearsal --lab /lab --data /data --out /out/run
```

The audit uses the verified local processor only. It validates the training
prefix, then replays both shuffled epochs and all development batches
through both paths. It checks the ordered identities and image hashes,
tensor names, shapes, dtypes, strides, inference flags and exact feature
and target-mask bytes. It also checks that encoding preserves the global
Python, NumPy and PyTorch CPU random states. A mismatch aborts before
writing `inputs.json`. This separately timed audit includes hashing and
cannot establish training speed.

## Compare two training runs

Reserve the same single GPU for both runs. Recheck occupancy and acquire
the shared device lock on each launch. Use the pinned GPU environment and
keep `OMP_NUM_THREADS=4`. Keep all training choices identical to the audit,
including the optional `--full` flag if applicable. Run these separately,
with a fresh model and private output mount for each.

```sh
/deps/env/bin/python -u /code/finetune/ocr_adapter/train_inputs.py \
    --mode serial --model base --rehearsal --lab /lab --data /data --out /out/run
/deps/env/bin/python -u /code/finetune/ocr_adapter/train_inputs.py \
    --mode prefetch --model base --rehearsal --lab /lab --data /data --out /out/run
```

Mount those completed `run/` directories and the audit output read-only
in a CPU-only container. Compare the training configuration, batch-order
digest, per-phase counts, all epoch losses, target counts and the exact
FP32 bytes of every adapter tensor. Each file is checked against its own
SHA-256 first. Safetensors metadata ordering can affect file hashes.
Do not claim parity if this comparison fails.

```sh
/deps/env/bin/python /code/finetune/ocr_adapter/compare_inputs.py \
    /audit/run /serial/run /prefetch/run
```

Use `training.json` for training wall time and throughput. This includes
validation and saving the adapter. It excludes initial verification, model
loading and the prefix probe. `input_timing` separates encoding wall time
from time the main thread waited for input. In prefetch mode encoding
overlaps training. Do not add those times together. Host peak RSS is the
Linux process high-water mark. Peak batch bytes count the tensor payload
alone. The instrumented runs record observed Torch encoder thread counts.
