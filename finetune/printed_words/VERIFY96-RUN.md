# Reproducing the two-reader number study

Use the [study protocol](VERIFY96.md) at `e635ebe`, [generator](../../eval/print_panel96.py)
at `7c9b0b9`, [OCR controls](read_control96.py) at `e538e4f`,
[training](train_verify96.py) at `5d8bf15`, and [inference](read_verify96.py)
and [verification](../../eval/print_verify96_study.py) at `b44b363`.
Keep all source material, images, logits, weights, text, references
and private receipts outside the repository. Use a fresh owner-only
lab. None of the commands needs a network connection or accelerator.

## Inputs

The primary and separate four-worker builds matched the complete
train and development receipts. An independent reconstruction of
the 20,928 groups found 22,784 numeric identities, including the
pair concatenations, and 1,920 distinct lexical families. There
were no matches on 173 comparable historical inventories. Eleven
additional digest lists depend on an older foreground detector.
Those lists are pinned, with overlap **unmeasured**. We used no
detector to select the data. The separate build would have stopped on any
attempt to use the line detector.

| Inventory | SHA-256 |
| --- | --- |
| Historical inventory list | `d29fbe362c557001acf1ebf85c3bb4b75e891606de20e4bc950c81e51b036fcd` |
| Training panel | `3f21d2c86b6c5f05a03eb1a54d5011198dcf09b7728da477c97caadf07343b41` |
| Training images | `6c8f90ab2030d9939c1b67962be7dc3963922e8d93fdaf891c28dce1f887f913` |
| Development panel | `f7876f7a93ef36425c102e2d5c9c045571b60ab95185e52aabcc9dc3a2939ba9` |
| Development images | `f69604eb074f765d53c566b9c8e3f12c9e9d69960db5b0549b3deb131b1c0091` |
| Training array receipt | `49304459f9e8363e387318f8bbf1cbc4d19e6897152b24b2f2e085e47f5ccd3b` |
| Development array receipt | `210be183417e3fb0152456882c3a711993d5cfac65f4849f52c9ac0774ecb7d2` |
| Independent pixel and label check | `ea54fd6c83a288f7b7544d6db98d8a310536cd9412ebf572c5c49fa8f5638651` |

Use Python 3.12.3, Pillow 10.2.0, NumPy 2.5.5 and the study 86
rendering environment. Set one OpenBLAS thread. Let `L` denote
the lab and `V` its fresh `verify96` directory. Pass the image
manifest SHA-256 as each input pin. The training panel pin is the
only label-bearing argument for array preparation.

```sh
umask 077
V="$L/verify96"
mkdir "$V" "$V/models" "$V/controls"
python3 -B eval/print_panel96.py "$L" "$L/panel96" --workers 4
python3 -B eval/print_verify96_prepare.py train "$L/panel96/train/inputs" \
  "$TRAIN_INPUTS" "$V/train" --panel "$TRAIN_PANEL"
python3 -B eval/print_verify96_prepare.py dev "$L/panel96/dev/inputs" \
  "$DEV_INPUTS" "$V/dev"
```

The array audit compared all 38,784 PNGs to 1,588,592,640 normalized
bytes and checked 239,616 training characters, including repeated
digits. The intensity floor of 16 applied once on training and
never on development.

## CPU training and anonymous reading

Use a separate CPU interpreter `M` with PyTorch 2.6.0+cu124,
safetensors 0.8.0, Pillow 12.3.0 and NumPy 2.5.1. Use four physical
cores per process, one inter-op and four intra-op threads. Keep CUDA
hidden. Run each seed once, each with a persistent shuffle generator.
The final stdout line of each fit is its receipt. Preserve the order
9601, 9602 for the seal. Run the six controls in order within each
family. Keep the original lock and timestamps. The observation
checks compare the UTC starts against the local model-lock time.

```sh
P=finetune/printed_words
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
"$M" -B "$P/train_verify96.py" fit "$V/train" "$TRAIN" 9601 "$V/models/9601"
"$M" -B "$P/train_verify96.py" fit "$V/train" "$TRAIN" 9602 "$V/models/9602"
"$M" -B "$P/train_verify96.py" seal "$V/models" "$TRAIN" "$A" "$B"
data="$L/panel96/dev/inputs"
"$M" -B "$P/read_verify96.py" "$data" "$V/dev" "$DEV" "$V/models" "$LOCK" "$V/learned"
for tag in marks-1217 marks-1218 marks-1219 joint-1217 joint-1218 joint-1219
do
  "$M" -B "$P/read_control96.py" --model "$L/amount86/$tag" \
    --lock "$L/amount86/models.lock" --tag "$tag" --data "$data" \
    --pin "$DEV_INPUTS" --out "$V/controls/$tag"
done
```

The separate replay matched both initial networks, every order and
learning rate, and all 45 gradient tensors for both first scheduled
batches before and after clipping. Both AdamW updates were exact.
The independent FP64 calculation on these batches differed by less
than 2.89 × 10⁻⁷ on the token gradient. First-step evidence SHA-256
`0412e0bd4135ff15dea5d33e8a092e8aebb7e5367855903c4adabee74f637f8e`.

## Reader and paired analysis

Return to the image environment. The [Reader observer](../../eval/reader_amount94.py)
checks its pinned sources at Reader `704f612` and always receives
the anonymous directory. Use four workers. Bind the eight observer
receipts in the order shown. The scoring stage verifies the sealed
observations again before joining references. The input array
receipts contain elapsed time. For a new reproduction, bind the
new array receipts in a separate copy of the driver and recompute
the source inventory before training or observation.

```sh
python3 -B eval/reader_amount94.py --data "$data" --pin "$DEV_INPUTS" \
  --reader "$READER" --out "$V/reader" --workers 4
python3 -B -m eval.print_verify96_study "$L" "$READER" freeze \
  "$LOCK" "$GLYPH" "$LEARNED" "$SOURCE" "${CONTROLS[@]}"
python3 -B -m eval.print_verify96_study "$L" "$READER" score "$INDEX"
```

| Fixed comparison | SHA-256 |
| --- | --- |
| Study 86 model lock | `1e6c201738a3c6bc2e1884253c874a78f7c5a390ff0a30380328fc9af5a46c0f` |
| Reader study 94 scripts | `b3429df223d7deabafd235813be0b5a7d37d699ac695e886c11de7714527c2df` |
| Study 96 analysis inventory | `8a9afbc075ed3bbc1338a0fb7f033fd13d79a460f908ab2e599b1baeb9ba69e0` |
