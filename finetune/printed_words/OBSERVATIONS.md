# Blind gap and CTC observations

[observe_confidence.py](observe_confidence.py) collects signals for a later
correctness estimator. It requires the fixed `syllable-27` checkpoint, batch
32 and the three original predictor files from `1337e86`. No references or
previous readings are inputs.

A temporary forward hook observes every signed logit returned by the gap
classifier during `read_scratch.predict`, including rejected cuts. It
returns nothing and is removed in a `finally` block. The collector checks
that applying the same inclusive zero threshold to those logits gives
the original word boxes. Each measured image goes through the original
predictor once. The warm-up is an invented two-mark image.

## Staging

Use a private directory outside version control. Set `BUNDLE` to a fresh
path. Stage only the four inference scripts. Their hashes are independent
of the working tree path.

```sh
umask 077
mkdir -m 700 "$BUNDLE"
for name in observe_confidence read_scratch scratch_net ink
do
  cp "finetune/printed_words/$name.py" "$BUNDLE/"
done
(cd "$BUNDLE" && sha256sum *.py)
```

| Script | SHA-256 |
| --- | --- |
| `observe_confidence.py` | `0d3df3e77ab18f58ffcebdbd7236f16034c3e7417e14c73f6ec764aa5d475fd5` |
| `read_scratch.py` | `08ba37f09c1fe3034ddf391d9b74f0c96bae639a26c1f2c361f7edb4baa18737` |
| `scratch_net.py` | `cb7b878c036c4cd407e60c594684d551213c8ea8a7a3c78fac44c5075799d1cd` |
| `ink.py` | `bcea3c1b5c6acabea6e82aeeaed614d453a53ada20fe34fd128f6eebb30ce172` |

Use the reserved single L40S, pinned offline PyTorch 2.8.0+cu128 environment
and [lab controls](../../docs/OCR-BENCH.md). Mount the bundle at `/code`,
the three checkpoint files (`printed.safetensors`, `training.json` and
`config.json`) at `/model`, and exactly one blind `inputs/` directory at
`/input`, all read-only. Mount a separate, empty, private writable directory
at `/out` for each execution. Leave `/out/run` absent. Keep network access
disabled. Do not mount split parents, scoring files or previous predictions.

Set `INPUT_SHA` to the digest of `/input/manifest.jsonl` pinned for the
intended run. Keep [validation](CONFIDENCE.md) sealed until the protocol
and estimates are frozen.

| Blind manifest | SHA-256 |
| --- | --- |
| Optional original development replay | `b0acc543d2e4aeabcae85178b4ad13e64fcd1a1d8b165757b7e23fd6bf23a1a6` |
| Confidence fit | `bccc9137b7831ad165e00cc097d33963b1840fbecaa4d343b6955633271f2901` |
| Confidence validation | `97aa477bffa295de9d0a917b45385b77983b2af386c8bc6cf94bef9fd5e4ce0d` |

```sh
python3 -B /code/observe_confidence.py \
  --model /model --input /input --out /out/run --tag syllable-27 --batch 32 \
  --model-sha256 ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2 \
  --input-sha256 "$INPUT_SHA"
```

## Output checks

The ordered `observations.jsonl` preserves `id`, `img`, `image_sha256`,
`width`, `height` and all original `words` entries, including empty readings.
Each word retains raw `text`, half-open `box` and the recognizer's
conditional CTC `score`. Each record adds three fields.

* `extent` contains the half-open bounding rectangle of visible thresholded
  ink, or an empty list when no ink was detected.
* `contrast` is the integer difference between the brightest and darkest
  pixel of the entire input.
* `gaps` is the ordered list of `[left,right,logit]` between ink runs.
  It is empty when there are no candidate cuts. Each nonnegative logit
  produced a cut. These weighted-training logits are uncalibrated.

`summary.json` binds the scripts, model, configuration, settings, input
manifest, observations, GPU, timing and peak allocator statistics. Batch
timing includes image loading, the hook and consistency checks. It excludes
model loading, warm-up and JSON writing. `predictions_sha256` hashes the
projection back to the original six keys in `read_scratch.py` byte format.
The collector does not write that projection to disk. On the private scorer
after the optional development replay, first verify the original and replay
model, batch and input digests. Then compare `predictions_sha256` to the
independently computed SHA-256 of the original `predictions.jsonl`.
Investigate a mismatch before drawing conclusions. Check
`observations_sha256` directly against the transferred bytes.

The CPU tests use synthetic ink, fixed synthetic logits and a simulated
device environment for the two CLI runners. They exercise projection byte
identity through a partial final batch, multi-chunk gap order and hook
cleanup. They do not establish numerical parity on a GPU.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 python3 -B -m unittest discover \
  -s finetune/printed_words -p test_observe_confidence.py -v
```
