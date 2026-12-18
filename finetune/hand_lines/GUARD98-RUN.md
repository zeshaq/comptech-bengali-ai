# Replaying the three handwriting layouts

Follow the [frozen comparison](GUARD98.md) at `4e521ee`. Use an
owner-only copy of the private lab with the original study 61
Both states, study 79 edge heads and study 67 and 74 input and
output archives. The new `guard98` directory and aggregate score
must be absent. Keep all data, predictions, local links and model
artifacts outside Git. Nothing here needs a GPU, service or network.

## Runtimes

Both interpreters use Python 3.12.3. M uses PyTorch 2.6.0+cu124
on CPU with NumPy 2.5.1 and safetensors 0.8.0. P is the study 74
image environment with NumPy 2.5.5, Pillow 10.2.0 and OpenCV 5.1.
BENCH74 identifies P's site packages for the existing private
image bridge. Keep the study 74 compiler for the temporary CPU
search binary. Use four physical cores per process. Assign M and P
to their interpreter paths and L to the lab root.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE ONEDNN_DEFAULT_FPMATH_MODE=STRICT
export MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export BENCH74="$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
G="$L/guard98"
V="$L/variation61"
taskset -c 16-19 "$M" -B -m eval.hand_crops98 "$L"
taskset -c 16-19 "$M" -B -m eval.hand_crops98 "$L" --replay "$CROPS"
```

The [builder](../../eval/hand_crops98.py) at `8a403e7` uses a pipe
between the image environment and the three frozen edge heads.
Check the first digest before replay. Require byte identity. A
separate build also matched. For original and natural widths sum
`box_r[2] - box_r[0]` and `natural` for every occurrence in the verified
links, separately by route. Do not deduplicate these totals.

| Receipt | SHA-256 |
| --- | --- |
| CROPS | `1a2d3e58c473adb8460b6fa5a91b5e7aa902d91769e46132ea7cb12d635e8f51` |
| INPUTS | `0ff8918d55bf3ba36a66d34de5c6f7498217126ed7a732da12b2bba83268e0e4` |
| Links | `5151d29208e35bb3b9d42fbe15ca5d859d40a3f926f58f2ef83af3d32b527262` |
| Study 61 lock | `6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d` |

## Anonymous CPU observation

Use the [observer](observe98.py) at `43e8b04`. Keep one process
per seed in the listed order. Preserve the three stdout digests
as S1, S2 and S3. Timed files have unique receipts on each replay.

```sh
mkdir "$G/emissions"
for seed in 1217 1218 1219
do
  tag="both-$seed"
  date -u +%FT%T.%NZ >>"$G/process-times"
  taskset -c 16-19 "$M" -IB finetune/hand_lines/observe98.py \
    --checkpoint "$V/$tag" --lock "$V/models.lock" --seed "$seed" \
    --blind "$G/inputs" --inputs "$INPUTS" --out "$G/emissions/$tag"
  date -u +%FT%T.%NZ >>"$G/process-times"
done
```

## Search and scoring

The [two searches](../../eval/hand_guard98_decode.py) at `8d54ad4`
use the same log-softmax and mixture. Python uses the original prefix
reference. The compiled full scan accepts all five widths. A single
zero-valued root gives each extension zero extra score for plain
beam. The weighted search uses the sealed four-gram. Keep the original
labels closed until both sets of 12 paths per crop agree exactly.

Capture the printed lock as EMITTED. Native and Python may run
concurrently on separate cores with that same input. Pass the two
printed receipts as NATIVE and PYTHON. Only the review step writes the
DECODED lock. The [scorer](../../eval/hand_guard98_score.py) at
`ea9ad9e` authenticates both decoders again before opening references.

```sh
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/usr/lib/python3/dist-packages
D=eval.hand_guard98_decode
taskset -c 16-19 "$P" -B -m "$D" "$L" freeze "$S1" "$S2" "$S3"
taskset -c 12-15 "$P" -B -m "$D" "$L" native "$EMITTED"
taskset -c 16-19 "$P" -B -m "$D" "$L" python "$EMITTED"
taskset -c 16-19 "$P" -B -m "$D" "$L" review "$EMITTED" "$NATIVE" "$PYTHON"
taskset -c 16-19 "$P" -B -m eval.hand_guard98_score "$L" "$DECODED"
```

See the [aggregate findings and evidence digests](../../results/GUARD98.md).
