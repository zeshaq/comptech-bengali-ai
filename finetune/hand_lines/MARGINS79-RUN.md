# Replaying the margin experiment

Use the [fixed training plan](MARGINS79.md) and [data attribution and
restrictions](MARGINS79-DATA.md). Keep the stage, models, readings,
individual identifiers, raw image digests, training arrays and all
intermediate results outside Git. The code refuses to replace existing
evidence. Use a private directory owned by the current user. Changing a
fit, software version or a runtime field such as a timestamp requires
a separately identified reproduction with new receipts.

## Training

First reproduce the 414-page stage. All 7,424 JPEG links must match.
Restore the six final detector states from the original selection lock.
Check the code against its method record, including the peak decoder.
Separate the 334 training scans before proposing boxes. The four edge
views for every assigned line and its normalized reference offsets go
to two numeric arrays. They contain neither writer identities nor text.

Use Python 3.12.3, PyTorch 2.6.0+cu124 on CPU, NumPy 2.5.1 and OpenCV
5.1.0. Point `BENCH74` to the benchmark site-packages for the additional
OpenCV binding. Keep the primary NumPy and Torch environment first.
In the following commands `L` is the private lab root and `M` this Python.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
stage=8a0c19a7127e310f587ec285f6039f4c07fe6e88616066ab62a00415a72b7e02
train=bbcd435997b6e71dca0f7e7eade01128b5a035eb139ac4cbbe35bd506336b414
boxes=173dd764ce9fd856380091f77df1b013146c26c3ce4d6c92cbe999cbf8240fd6
"$M" -B -m eval.hand_margin_inputs79 "$L" --source "$stage" --replay "$train"
"$M" -B -m eval.hand_margin_boxes79 "$L" --replay "$boxes"
```

The first run omitted the first replay flag, then checked the complete
export. It trained three separate processes on disjoint CPU cores using
`python -B -m eval.hand_margin_train79 "$L/margin79" --train "$train" --seed 1217`
and the same command for 1218 and 1219. The final lock uses the same
module with `--seal` and the three fit digests in ascending seed order.
The second replay verifies the pinned models before proposing the 80
comparison layouts. All arrays are in original proposal order. The
unchanged boxes must reproduce the first detector pass.

| Seed | First / final training loss | Training seconds | Fit SHA-256 |
| --- | ---: | ---: | --- |
| 1217 | 0.03133 / 0.01813 | 56.67 | `f3c1fd6b3b1c63ce8bf974541ba10568dcdc17861949ebe37f59ff3c33d40df6` |
| 1218 | 0.03091 / 0.01615 | 53.47 | `bb511925717cea3fa1dc2a0062bce8b065c207ac5d2a9827bf512ca20e9f847c` |
| 1219 | 0.03179 / 0.01838 | 55.42 | `b83e04b8ab8c9bf80895ed885337ea8ebe1a243e6c858e13a86475be9a10aa9d` |

The detector proposed 6,043 rows against 6,046 training annotations.
An independent maximum-cardinality and rational-IoU assignment matched
all 6,038 training pairs, including 26 without transcription links.
Five assignment components had competing edges. Every one of 24,152
strips and all targets reproduced. Of these, 5,967 strips needed white
space outside the scan. Fifty-eight target rows required at least one
shift beyond the allowed correction size. Retain their full loss.
Training included 24 epochs of 95 batches, with 22 examples in each
tail. All three runs had 22,625 learned parameters, 2,280 steps and
verified initial and final tensor fingerprints. The models lock is
`d03217b3d525a43e01a4ce28ab8ac0cfd42042fa19d3818e7a002df0bacde754`.

## Observation input and verification

Return to the [fixed study 67 image stack](LAYOUT67.md). The image
export uses the same height-48 LANCZOS resizing, side padding and width
buckets. Keep the annotation route for interpretation only. Each of
the four routes contributes 1,410 ordered occurrences. The three
predicted routes keep the original count even when a prediction is
an extra or a reference is missing. Only the 1,405 linked annotation
rows can supply transcription labels.

Independent inference reproduced the three-head averages, signed caps,
all displacements and route order. There were no degenerate corrections.
The four layouts contained 5,564 distinct page boxes. A one-column
white difference became identical to the side padding in one case.
The 5,563 distinct padded rasters occupy 1,833, 2,956, 696 and 78
slots at widths 512, 768, 1,024 and 1,280 respectively. There are no
unsupported widths. Independent rasterization verified every occurrence.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/usr/lib/python3/dist-packages
crops=bb6fde90a7b4fba441e3dafc006328d743af2b05e523352273da63bc49d028da
"$P" -B -m eval.hand_margin_crops79 "$L" --replay "$crops"
```

Only the four image arrays and their anonymous inventory from
`margin79/inputs` may enter the isolated observer. Use the same three
Both readers in seed order with unmodified native FP32 emissions.
The [observer](../../eval/hand_margin_observe79.py) raises the inventory
limit to 6,000 rows and retains all 176 batches per reader including
four tails. On the workstation, use the [frozen prior](../../results/PRIOR80.md)
to avoid reopening the earlier training texts or fitting arrays.
Check every logical winner, marker, length, transfer and digest.
The [score driver](../../eval/hand_margin_score79.py) only parses the
approved linked reference suffixes after the predictions are sealed.

| Frozen item | SHA-256 |
| --- | --- |
| Anonymous inventory | `4e7d2c938e2df5e618b351b76a2656dccd2d0df1155ef8422bb06dd0670e7dd6` |
| GPU observer | `bad33a63e042dbe0d577254711ab5e6e1a18cd16571ceef057a30c1ea28de7da` |
| Isolated run bundle | `70d21fce793282228c6b737cb89e701f60286ae6f0fe510fd5b0a5b3351eb4ce` |
| Scoring plan | `5f426ac8c5187960751e7067c46c4e383c6ea206ede8d048f575004b455bda79` |
