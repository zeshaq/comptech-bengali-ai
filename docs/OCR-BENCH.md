# Offline OCR benchmark

Use [the model operations checklist](MODEL-OPERATIONS.md) first. This runner
loads the two local PaddleOCR-VL snapshots used on 17 December 2026.
It has no server, no model repository Python and no application caller.
Product requests go through AI Gateway. Document Reader owns page and line
preparation, geometry, response validation and evidence.

| Flag | Hub repository | Pinned revision |
| --- | --- | --- |
| `base` | [hasanmdsadadul/PaddleOCR-VL-1.6-Bangla](https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/tree/1429249a4aff1455812af052e58701cf2462684c) | `1429249a4aff1455812af052e58701cf2462684c` |
| `v1` | [zeshaq/comptech-paddleocr-bangla](https://huggingface.co/zeshaq/comptech-paddleocr-bangla/tree/89dff80b34cb7c70e914d75deb67d3ab414a3c02) | `89dff80b34cb7c70e914d75deb67d3ab414a3c02` |

Both have a CC BY-SA 4.0 licence file and an upstream Apache 2.0 notice in
`LICENSE-PaddleOCR-VL-1.6`. Keep both. The [reviewed AI Gateway
policy](../results/reader-gateway.md) allows only Apache 2.0 or MIT model
weights. Both checkpoints remain offline.

## Inputs

Use Python 3.11, PyTorch 2.8.0 (CUDA 12.8), Transformers 5.14.1, Accelerate
1.13.0 and Pillow 11.0.0 for inference. The lab mounts the previously
prepared environment at `/deps`. Each snapshot contains exactly the top-level
`.json`, `.safetensors`, `.model` and `.jinja` files at its pinned revision,
under `LAB/<repository basename>/<revision>/`. Optional `README.md`, `LICENSE`
and `LICENSE-PaddleOCR-VL-1.6` files are ignored by the digest. Stage only
these files. A Hub cache with links, Python, subdirectories or extra files
will fail verification. The pinned digests were computed after verifying
the original manifest's LFS SHA-256 and Git blob hashes. For each filename
in sorted order, append its UTF-8 bytes, one zero byte and the 32 raw bytes
of its file SHA-256 to the snapshot SHA-256.

Provide a read-only directory with images and a UTF-8 `manifest.jsonl`.
Each line needs a unique string `id` and an `img` path relative to that
directory. A supplied `image_sha256` must match the file. Other fields
such as `ref`, `kind` and `condition` are copied to the predictions locally.
The model sees only the RGB image followed by `OCR:`. Keep all inputs,
predictions and logs outside Git. Use invented or cleared data only.

## Reproduction on the lab host

Copy `scripts/bench_ocr.py` from the reviewed commit into a new, private
directory on the host. Set `CODE` to its absolute directory, `INPUT` to
the absolute path to the read-only test set and `GPU_UUID` to a reserved
device ID including the `GPU-` prefix. Check reservations and recheck for
active jobs. A local advisory lock alone cannot establish availability.
Start with batch size one and inspect headroom before trying larger batches.

```bash
set -euo pipefail
umask 077
lab="$HOME/bangla-eval-20261217"
model=base
batch=1
exec 9>"$lab/$GPU_UUID.lock"
flock -n 9
test "$(nvidia-smi -i "$GPU_UUID" --query-gpu=uuid --format=csv,noheader)" = "$GPU_UUID"
active=$(nvidia-smi -i "$GPU_UUID" --query-compute-apps=pid --format=csv,noheader)
test -z "$active"
nvidia-smi -i "$GPU_UUID"
out=$(mktemp -d "$lab/ocr-${model}-b${batch}.XXXXXX")
echo "$out"
sudo -n docker run --rm --user "$(id -u):$(id -g)" --read-only --network none \
  --cap-drop ALL --security-opt=no-new-privileges --tmpfs /tmp:rw,nosuid,size=2g \
  --shm-size 1g --gpus "device=$GPU_UUID" -e USER=ze -e HOME=/tmp \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_PROGRESS_BARS=1 \
  -e OMP_NUM_THREADS=4 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$lab/PaddleOCR-VL-1.6-Bangla:/lab/PaddleOCR-VL-1.6-Bangla:ro" \
  -v "$lab/comptech-paddleocr-bangla:/lab/comptech-paddleocr-bangla:ro" \
  -v "$lab/deps:/deps:ro" -v "$CODE:/bench:ro" -v "$INPUT:/input:ro" -v "$out:/out" \
  pytorch/pytorch@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385 \
  /deps/env/bin/python -u /bench/bench_ocr.py --lab /lab --model "$model" \
  --input /input --out /out/run --batch-size "$batch"
exec 9>&-
```

Run the block as a script so the lock closes on any failure. Each invocation
creates a fresh output. Keep the previous `out/` directory intact. Use
`--limit N` only for development. It selects the first N rows.

## Measurements

The processor left-pads batches. Decoding starts at the padded input width,
uses BF16, greedy generation, KV caching and a 256-token cap. Useful output
tokens include the first EOS and exclude later batch padding. A response
hitting the cap without EOS is marked `truncated`. Empty and truncated
responses stay in the predictions. Exceptions abort the run. Only score a
successful process with a complete `summary.json` and all expected rows.

* `predictions.jsonl` adds `engine`, `revision`, `image_sha256`, `tokens`,
  `truncated` and `prompt_tokens` (the unpadded input length including visual
  tokens). `raw_hyp` is decoded text after skipping special tokens, with
  whitespace preserved. `hyp` strips outer whitespace as in the handoff.
* `batches.jsonl` records counts, padded width and synchronized timings.
  `generate_seconds` covers model generation on prepared GPU tensors.
  `seconds` spans image opening through text decoding. It excludes result
  writing, initial file verification, model loading and a separate warmup on
  the first batch. The first batch is then run again for measurement.
* `summary.json` reports hashes, hardware, decoding, total counts, warmup,
  summed timings and throughput from total examples or useful tokens over
  summed batch seconds. Percentiles use nearest ranks of batch durations.
  They describe completion of a whole batch, with no queueing or transport.
  Peak allocated and reserved memory are PyTorch allocator measurements
  after resetting peak counters following warmup. They include resident
  weights and exclude some driver and non-PyTorch allocations.

Batched BF16 output may differ from singleton output. Compare identical
inputs and score both. An increased batch size does not simulate independent
concurrent gateway requests.

## Loader checks

The built-in v1 vision configuration needs `return_dict=True`. Set the flag
in memory to avoid tuple output without modifying the snapshot. In
Transformers 5.14.1 the generic default RoPE validator in
`modeling_rope_utils.py` warns about `mrope_section`. PaddleOCR's own
attention in `models/paddleocr_vl/modeling_paddleocr_vl.py` reads that key
and `apply_multimodal_rotary_pos_emb` repeats the list to split 128 channels
as `[16,24,24,16,24,24]`. On each snapshot an instrumented run of eight
invented lines plus one warmup, batch size four, observed 756 calls with
`[16,24,24]` and 128-channel heads. Keep the setting and the warning
visible. The runner rejects changed section sizes, head dimension, RoPE
type or theta. Recheck on any dependency upgrade.

CPU checks require no weights or GPU.

```bash
python3 -m unittest discover -s scripts -p 'test_bench_ocr.py'
```

## Synthetic line protocol

`eval/render_ocr_lines.py` generates three separate corpora from invented
strings, the repository's fonts and Pillow with libraqm. It does not read
any Document Reader examples, training sets, real documents or predictions.
Generate into fresh directories outside Git.

```bash
python3 eval/render_ocr_lines.py dev "$HOME/ocr-dev"
python3 eval/render_ocr_lines.py test "$HOME/ocr-test"
python3 eval/render_ocr_lines.py negative "$HOME/ocr-negative"
```

* Use `dev` to sweep batch sizes 1, 4, 8, 16, 32 and 64 subject to free
  memory. The 32 short and long development lines use repeated templates.
  Report throughput, latency, memory and changes from singleton decoding.
* Keep `test` out of training and prompt selection. Evaluate both checkpoints
  at preselected batch sizes 1 and 16 on all 64 new strings. This includes
  40 Bangla, 16 mixed Bangla/English or mixed numeral lines and 8 English
  lines. Batch 16 gives 16 timings per model, with no final partial batch.
  A change relative to batch 1 must be reported even when totals tie.
* Run `negative` separately at batch size 16. All 16 samples have no text.
  Count nonempty responses, responses containing letters or numbers, and
  token cap hits. Keep them out of printed-text error denominators.

Each printed string appears in two fonts, both clean and degraded, giving
128 development and 256 test images. The Bangla fonts are Noto Sans Bengali
and Noto Serif Bengali. The other lines use Hind Siliguri and Kalpurush.
Degradation combines a 1.2° rotation, Gaussian blur, half-size resampling and
a JPEG round trip. All variants of each string stay together in manifest
order. They are repeated observations of one source. These synthetic trials
do not measure handwriting, naturally noisy scans or end-to-end accuracy.

## Scoring synthetic lines

Run the scorer in the model worktree. Keep each complete run with its
manifest. List the singleton run first to count differences in raw and
normalized text. Use the same model if comparing batch sizes. Run the
text-free controls separately, with their own manifest.

```bash
python3 eval/score_ocr_lines.py "$HOME/ocr-test" "$SINGLETON/run" "$BATCHED/run"
python3 eval/score_ocr_lines.py "$HOME/ocr-negative" "$CONTROL/run"
python3 -m unittest discover -s eval -p 'test_ocr_lines.py'
python3 eval/test_gcer.py
```

The scorer checks record order, input digest, labels, image hashes, revision
and totals. It prints per-slice aggregate counts only. Sum line-level
Levenshtein edits and divide by total reference units. `cp` uses code
points, `g` uses `gcer.seg` graphemes including spaces, and `w` uses
whitespace-separated words. All use `gcer.norm` for NFC, whitespace and
danda normalization. `exact` compares the normalized strings. No punctuation,
spelling or script corrections are applied.

For a digit-bearing reference, `digit_changes` counts a line once if the
sequence of decimal digits differs, including dropped, reordered, extra
or script-substituted digits. `digit_value_changes` repeats this comparison
after mapping each digit to its decimal value while preserving order and
leading zeroes. `invented_digits` counts lines where only the prediction
contains digits. These diagnostics cannot validate full numeric values.
The main metrics still penalize punctuation and spacing changes.
`alphanumeric` on negative controls means at least one Unicode letter or
number. Even a punctuation-only response counts as `nonempty`.

## Optional CUDA graph experiment

Keep `bench_ocr.py` as the default and rollback target. The separate
`scripts/bench_ocr_graph.py` runner is an offline experiment for a single
process and one model. Its decode hook is specific to PaddleOCR-VL,
PyTorch 2.8.0+cu128 and Transformers 5.14.1. It checks these pins on load.
It does not serve requests, modify model files or load external kernels.

Use the same lab container command with **both** scripts in `CODE`.
Substitute `/bench/bench_ocr_graph.py` for `/bench/bench_ocr.py` and add
`--strategy static` for the control, then `--strategy graph` in another fresh
run. Use identical images, ordering and batch size. Keep the ordinary
dynamic-cache benchmark as a third control. Use `dev` for measurement and
`stress` for cache replacement and a final partial batch.

```bash
python3 eval/render_ocr_lines.py stress "$HOME/ocr-stress"
python3 eval/score_ocr_lines.py --experimental "$HOME/ocr-dev" \
  "$DYNAMIC/run" "$STATIC/run" "$GRAPH/run"
cmp "$STATIC/run/predictions.jsonl" "$GRAPH/run/predictions.jsonl"
python3 -m unittest discover -s scripts -p 'test_bench_ocr_graph.py'
```

The extra `stress` set reorders 35 development images, enlarging two to
increase the input lengths. Run it at batch 8. Compare raw prediction files
on the static control and graph path, including token counts. Inspect
`decode_experiment` in each summary. The ordinary runner SHA remains in
`script_sha256` and the experimental wrapper has a separate pinned SHA in
`decode_experiment.script_sha256`. The synthetic scorer accepts and labels
experimental summaries only with `--experimental`. Other callers reject
them by default. Use one invocation per model, device, batch size and
manifest. The experimental scorer verifies the pinned runtime, both SDPA
backends and matching controls. It also checks that the warmup's size,
width and token sum match the first measured batch. To reconstruct graph
counts, it assumes those two greedy batches have the same longest output.
The first token comes from prefill. Each remaining step runs through the
decode hook until the longest output ends. Each cache needs two eager
steps before its first replay. The scorer rejects unused graphs and
inconsistent counts.

Both experimental modes use a static KV cache with a 512-token initial
floor. Transformers can replace it for larger prompts or a different batch
size. Static and dynamic caches can produce different BF16 text. The graph
path captures only one-token decode after two warmup steps per new cache.
Image processing and prompt prefill stay eager. Before each replay, copy
the current token IDs, position IDs and attention mask into fixed buffers.
A new cache discards the old graph. The summary counts captures and replays
including warmup. A run with zero replays provides no graph performance
evidence. Never share this mutable cache or graph between simultaneous
requests. Revalidate after changing the model or software versions.
