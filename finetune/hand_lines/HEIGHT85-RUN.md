# Reproducing the paired height comparison

Use the [prespecified procedure](HEIGHT85.md) at `28ed3c2` and its
[attribution and split](DATA.md). The training and GPU observation
entrypoints are fixed at `865511a` and `e4d4a1a` respectively.
The CPU seal is at `cc8ebd6` and paired analysis at `fd816b3`.
All outputs, raw traces, GPU identities and checkpoints stay in
owner-only storage. Do not replace completed outputs.

## Isolated fits

Use one reserved L40S, pinned PyTorch image
`417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385`,
no network, four Torch host threads, eight CPU quota, 18 GiB RAM
and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Verify availability and
the exclusive device lock before each process. Record UTC start
and finish, available memory and the host transfer list. In a
fresh process run [the check](check_height85.py) with invented
pixels only. Check FP32 and BF16 initial identity, the exact
seed 1217 baseline state and enabled and disabled gradients before
any fit. Keep the resulting standard output as `probe.json`.

Run [the trainer](fit_height85.py) once per scheduled condition
and seed in the fixed order. Mount only the original fit arrays
read-only with the environment and verified training code. Keep
each final directory under `height85/TAG` on the workstation. The
host digest list `TAG.hashes` covers `lines.safetensors`, `config.json`
and `training.json`, in order. The [CPU checker](../../eval/line_height85_seal.py)
rebuilds the earlier three Both controls, checks every training
epoch, the exact tensor layout and restored gate norm and binds
the full list before any observation.

```sh
python -B /code/fit_height85.py --train /fit --condition "$ARM" --seed "$SEED" --out /out/run
python3 -B -m eval.line_height85_seal "$LAB" --probe "$PROBE" \
  --observer 636e9b4cd7adf2490bb8d95c02d810fe87f1ef5a812d2bea11b5cd90b200eb88
```

## One frozen state per observation

Mount one state, the new sealed roster, code and only anonymous
blind arrays. Run [the observer](emit_height85.py) once per tag
in fit order, with a fresh process and output each time. The
height switch is outside the serialized weights. Verify it against
the tag and norm before and after loading, then on both sides of
collection. Retain the unchanged [FP32 collector](emit_variation.py).
The separate workstation directory `height85/emissions/TAG`
contains the summary, predictions, paths and three logit arrays
in ascending width order. Keep the matching receipt alongside.

```sh
python -B /code/emit_height85.py --tag "$TAG" --pin "$PIN" --lock /models.lock \
  --checkpoint /state --blind /blind --out /out/run
```

## CPU replay

Set OpenBLAS, MKL and OpenMP to one thread. Use four CPU workers
inside the compiled decoder. Seal all greedy frame checks before
running the [two decoders](../../eval/line_height85_decode.py) on
the same probabilities. Preserve each of the four printed digests.
Only open the references after the two engines agree. The
[scorer](../../eval/line_height85_metrics.py) compares the new
Uniform runs with the exact archived controls and applies every
research gate on the same eight folders.

```sh
python3 -B -m eval.line_height85_decode freeze "$LAB" --pin "$PIN"
python3 -B -m eval.line_height85_decode "$ENGINE" "$LAB" --pin "$PIN" --run "$RUN" --arm "$ARM"
python3 -B -m eval.line_height85_decode score "$LAB" --pin "$PIN" --run "$RUN" \
  --receipts "$UNIFORM_NATIVE" "$UNIFORM_PYTHON" "$ADAPTIVE_NATIVE" "$ADAPTIVE_PYTHON"
```

| Private source bundle | SHA-256 |
| --- | --- |
| Training and device probe | `5ad21c8a96e0d7e60b5bfe76e64b5d403cc36a70126125ccb2e8cb9e519cee6d` |
| Observation | `778da8827a92d42b9d2480272e309e798c1823af1d3f01eb9a4f24b2109f0060` |
