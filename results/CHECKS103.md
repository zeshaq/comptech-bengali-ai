# Offline regression checks on 18 December 2026

**1,976 checks passed across 333 files.** The final tally keeps one
successful run for each test file at Bengali AI revision `138e243`.
It excludes failed setup attempts, skipped runs and duplicate runs.
Every listed file ran without skips in its selected environment.
These checks exercise the software and archived evidence. See the
[pilot criteria](../docs/ACCEPTANCE.md) for the separate product test.

| Directory | Test files | Passed |
| --- | ---: | ---: |
| eval | 170 | 1,111 |
| finetune | 113 | 597 |
| llm-eval | 32 | 165 |
| scan-service | 10 | 56 |
| scripts | 8 | 47 |

The private index records the source SHA-256, log SHA-256 and count
for each file. Its SHA-256 is
`8d6d6f5637c4fa923f417bd9030f92c1fcdde7b2abf5373e0a81e80339bfc99d`.
The logs contain timings, so fresh runs will have different hashes.
An independent reviewer verified all 666 source and log hashes and
the roster against Git. The logs account for 1,973 unittest cases
and three standalone checks. Nine superseded logs covered files
already counted. The review used the saved evidence and could not
verify interpreter flags from the logs alone.

## Repeating the checks

Use a separate process for each file. Several tests import modules
by their short names, use different versions of the image libraries
or install a process-wide socket restriction. From the repository
root, take tracked `test_*.py` files plus the 14 `eval/*_test.py`
files. The two `finetune/v2/build_*_test.py` programs build datasets.
Leave them out. Keep logs private. Disable GPU access and model
downloads. The Claude comparison tests read archived replies or
invented fixtures and require no API key.

Use Python 3.12.3 on the workstation. For normal discovery include
the repository root and `eval` in the module search path. Run each
file with the chosen interpreter, relative directory and filename.
Load `eval/test_*.py` as package modules to preserve relative imports.
The direct invocations below take precedence over discovery.

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "$DIRECTORY/$BASENAME" == eval/test_*.py ]]
then
    "$PYTHON" -B -m unittest -v "eval.${BASENAME%.py}"
else
    "$PYTHON" -B -m unittest discover -s "$DIRECTORY" -p "$BASENAME" -v
fi
```

* **Image and scoring tests** used system Pillow 10.2.0, GI and
  Rsvg, with NumPy 2.5.5 and OpenCV 5.1.0 available from the Reader
  benchmark environment. Use this for `eval`, `scan-service`,
  `test_bn_integrity`, the hand number render and distractor tests,
  the OCR adapter BPS quality and training mark clean-up tests, and
  the printed word tests for syllables, confidence rendering,
  alpha_train, amount86_train, spacing_render and type63_train.
  Run `python3 -B eval/test_gcer.py` directly. It calls three
  assertion-based tests and prints `ok`.
* **CPU model tests** used Torch 2.6.0+cu124, safetensors 0.8.0,
  Pillow 12.3.0 and NumPy 2.5.1. Use this for the remaining training,
  language and benchmark tests, plus the evaluation modules for
  edge79, hand_margin_boxes79, hand_margin_training79, hand_select74,
  line_variation_seal and token_runs. Run the observe98, observe102,
  letter100, seal_letter100 and train_pooled100 tests directly with
  `-IB` and four OpenMP and MKL threads.
* **Reader and Gateway** require the pinned local Git objects.
  Run the two [fields92 tests](READER-FIELDS92.md) directly with
  system Python and `-IB`. Use the [offline drill interpreter](../eval/READER-ROLE99-RUN.md)
  and `-IB` for reader_pilot_transport, reader_role99 and
  reader_budget103. Use that interpreter with `-B` and a clean
  module path for reader_native_shapes. Count the isolated cases
  once, excluding the discovery wrappers.
* **Vision offsets** require Torch 2.8.0+cu128 and Transformers
  5.14.1. The workstation skipped one of the two tests. We verified
  all four source files against the local tree and reran both in
  the [pinned lab container](../docs/OCR-BENCH.md) on CPU with
  network and GPU access disabled. Both passed. The generic
  `mrope_section` warning remained visible. The [loader check](../docs/OCR-BENCH.md#loader-checks)
  documents how PaddleOCR consumes this setting.

Set `CHECK_PRINTED_RENDER=1` for the locked renderer. Point
`GRID69_LAB`, `SUPPORT91_LAB` and `SCHEMA66_LAB` at the private lab,
`BENCH74` at the benchmark package directory and `PACKED_SOURCE24`
at the [archived training sources](OCR-PACKED-TRAINING.md).
Check the totals and skips explicitly. An empty or skipped run
does not verify the corresponding behavior.
