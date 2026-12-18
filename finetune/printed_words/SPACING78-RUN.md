# Printed boundary training and blind observation

The repeated Varied fit reproduced every epoch's original loss and
all final tensor bytes. The [four fixed fits](SPACING78.md) finished
on a single reserved L40S on 17 December 2026 UTC. The model lock
was made after independent CPU inspection and before any observation.
The [panel](PANEL78.md) and [review comparison](REVIEW81.md) have
separate protocols.

## Fit receipts

| Head | Encode s | Fit s | Total s | Last objective | Last ordinary loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Varied | 3.908 | 34.810 | 45.065 | 0.00010307 | 0.00010307 |
| Relative | 3.848 | 38.244 | 46.671 | 0.00010678 | 0.00010678 |
| Focus | 3.894 | 35.846 | 44.292 | 0.00023665 | 0.00020574 |
| Both | 3.903 | 39.984 | 48.456 | 0.00022105 | 0.00019130 |

The last two rows optimize the additional emphasis on difficult gaps.
All losses are on training exposures. Total time runs from process
setup within the trainer through weight serialization. Peak allocation
was 2,428.22 MiB and peak reservation was 4,202 MiB for every fit.

Each fit started with 24 common tensors. Both relative projections
started at zero and updated every one of their 512 parameters. All
training runs recorded identical probe, order, supervision and feature
digests. The reviewer independently regenerated all fourteen permutations,
including the 138-row tail, for 4,144 updates. They decoded every
Safetensors file independently of the model loader, checked parameter
values, metadata, finiteness and fingerprints and also reloaded the
states strictly. The new Varied metadata changes its container digest.

| Artifact | SHA-256 |
| --- | --- |
| Source bundle inventory on the host | `a947d295699ccd3ac47d6dcf6ba0abfdc4881b21d9ae604ba07c16640c949ec1` |
| Order of training indices | `433c5e932537584ab80af31f9686590c72b143a10923f82c01b04228bb3f89e0` |
| Initial probe | `d91fc5c5c9795d4f081813886f63483469b77944189aadd80800abc92b644189` |
| Varied state | `a4a6518911de044ac2a87861214611b0a84cdc35d5e68a638e189ebce276f146` |
| Relative state | `ce5bca0641b4a660ccbe31730c76eede214931f0c4fbe8620b9722a31ea00f4b` |
| Focus state | `9f4821e0049d11b9469fef244febfa5b7f2f48154052fcb2d1b286e3e96efc18` |
| Both state | `98ecd226a6bce87633bc84f63bcffe2125b18ef679c64970c863908b2fb0a3ff` |
| Reviewed model lock | `daf9b4176d8561de201a18e8068b46fd298cd0999be8743d20c0703968c3431f` |

## Reproduction

Use the code at `d96dd52` in separate offline containers, with
PyTorch 2.8.0+cu128 and the image digest
`417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385`.
Use four OpenMP threads, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
`HF_HUB_OFFLINE=1`. Keep all inputs read-only with a new output
directory per arm. Use the original study 59 training arrays, frozen
printed model, narrow extractor and previous Varied report.

```sh
python -B /code/train_spacing78.py --model /parent --weights /head \
  --data /views --extra /extra --ordinary /ordinary --previous /previous.json \
  --arm "$ARM" --out /out/run
```

For each arm keep the host SHA-256 list, in order, of
`training.json`, `config.json` and `context.safetensors`. Place the
files in `spacing78/fit/ARM` and receipt alongside at `ARM.hashes`.
On the workstation run `python3 -B finetune/printed_words/spacing78_lock.py "$L"`
with the private lab root. Verify the digest after transferring the
resulting lock. Retain the original Varied model as rollback.

For observation mount only the anonymous panel inputs at `/data`.
Use all four fits, the original head and parent, the two historical
receipts and one study 42 mixed reader at a time. Keep the network
disabled. Set SEED to 1217, 1218 and 1219 in order.

```sh
python -B /code/read_spacing78.py --parent /parent --weights /head \
  --model /model --data /data --previous /previous.json --history /history.lock \
  --lock /models.lock --pin "$MODELS" --seed "$SEED" --out /out/run \
  --varied /varied --relative /relative --focus /focus --both /both
```

For each seed retain its independent host receipt for `summary.json`,
then the four JSONL files in arm order. Verify these under
`spacing78/reads`. On the workstation pass the three receipt hashes
in seed order. Lock every referral decision before either scorer sees
the labels. Use private storage, a fresh scoring destination, system
Python and the [rendering environment](PANEL78.md#private-reproduction).

```sh
umask 077
set -euC
source78=c3c5d55ed12596cc111ce1411c1ce6f918252265ed4f9e876c724f10099b8ad3
source81=2171b3f2f48e9f3504158f345ef63a3d58e8e4bc23b1d45e0514f67dadcf0c2b
vote=$(python3 -B -m eval.print_review81_decisions "$L" --models "$MODELS" --host "$A" "$B" "$C")
python3 -B -m eval.print_spacing78_study "$L" --lock "$MODELS" --host "$A" "$B" "$C" \
  --source "$source78" > "$L/scores/spacing78.json"
spacing=$(sha256sum "$L/scores/spacing78.json" | cut -c1-64)
python3 -B -m eval.print_review81_study "$L" --decision "$vote" --spacing "$spacing" \
  --source "$source81" > "$L/scores/review81.json"
```
