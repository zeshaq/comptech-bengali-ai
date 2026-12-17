# Reproducing the controlled printed amount fits

Use the [amended design](AMOUNTS86.md), [training construction](AMOUNTS86-TRAIN.md)
and [development generator](../../eval/print_amounts86.py). All amounts,
codes and words are invented. The study uses one near-horizontal
rectangle at a time. Preserve the single-region assumption for every
input, including blanks and two-value controls. Only original
`ink.Line.observe` with cuts suppressed is allowed here.

## Evidence before recognition

The 1,536 sources paired each amount with its exact digits and two
captures per view. We included 384 codes, 192 new words per language,
128 pairs and 64 paper controls with both captures. The 2,496 sources
gave 4,032 clean and 4,032 JPEG 65 observations. Each image is a
grayscale PNG of 512 by 80 pixels. Of 13,561 proposals, 11,062 fell
outside the digest bands and three collided with earlier aliases.
There was no filtering on detector output or recognition quality.

A separate implementation reproduced all 8,064 PNGs and pixel hashes,
all 4,096 original word boxes and all 116 historical exclusion lists
(1,731,834 rows). It found no historical or cross-partition collision
across the applicable image, ink, word and numeric checks. It counted
2,304 distinct reserved numeric sequences, including each concatenated
pair, 35,328 aliases and 2,688 families. The 256 amount cells each
contain six sources. Half of all amounts have an initial zero.
The 384 codes include all 52 uppercase and lowercase Latin letters.
There are 96 codes for each case combination and 128 codes with
adjacent letters. Pair gaps span 26 to 38 pixels.

A second training audit checked all 49,152 resized training crops,
using an independent implementation of the threshold and geometry.
The 36,864 distinct results and 12,288 intentional copies were
byte-identical. Every training currency and punctuation mark retained
some foreground in the source extent. That extent clipped parts of
commas on 5,083 of 12,288 Marks inputs and 5,346 of 12,288 Joint
inputs. The training protocol leaves this effect in place. Neither
the audit nor the location check establishes character legibility.
There was no development detector review before observation.

| Private record | SHA-256 |
| --- | --- |
| Source order | `f41423dc2b8c71bfd1c0ae17879a014741967e1957c9a14bae6eb7d2327cf67c` |
| Reference manifest | `370148c0e93094d7d3997ca7c38b1246d3b4fd7f2c77dff2aadafdfbcc67dc4e` |
| Blind manifest | `27e7e4346eda893c97051f4cd0b6464a7dd6467babae2caa16e90916d40eb185` |
| Development summary | `b4c570f33970d1d48d9dcbf705e8a89c40c7d019e0e0cd4766e877e1818ec895` |
| Training summary | `b997862b2ddf320088bef396bec1c93a223db015fe967c0d23b38ce99a2796ee` |
| Preflight | `f57c9af646100d6ce66d31db4a24588b5bc78b5d3f81ceb45594f3bce691c2eb` |
| GPU bundle | `5a46a172ddb426ea8612fed9a99498c6c21729210f62f44b5323f61355d5a7a9` |
| Scoring sources | `678aca540c294b8eb68a99469a3f8d9dd78179d9ef922f6c0526e23842b0816a` |

## Commands

From the repository root use code at `9c8579d`. Set `L` to an
owner-only lab directory outside Git. Prepare the training stage
as `amount86-train` and use the same Python and rendering libraries
for the following steps. Use the summary digests above as `TRAIN`
and `DEV`. The verified training stage matched the separate dry run.

```sh
set -euC
umask 077
python3 -B -m eval.print_amounts86 "$L" "$L/amount86-dev"
python3 -B -m eval.print_amounts86 "$L" "$L/amount86-dev" --verify
python3 -B -m eval.print_amounts86_seal "$L" --pack "$DEV" --supplement "$TRAIN" --preflight
```

Use the same offline L40S image as the [spacing fits](SPACING78-RUN.md).
Keep `OMP_NUM_THREADS=4`, `HF_HUB_OFFLINE=1` and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Mount each input read-only.
Use a fresh, network-disabled process with a separate private output
directory for every fit and every observation. For training supply
only the 16 supplemental arrays and summary, syllable-27 state and
the original rehearsal stage. The earlier monitoring arrays are
discarded before optimization. The [trainer](train_amounts86.py)
receives no development images. Follow the fixed schedule in
[read_amounts86.py](read_amounts86.py).

```sh
python -B /code/train_amounts86.py --parent /parent --panel /panel --extra /extra \
  --arm "$ARM" --seed "$SEED" --out /out/run --supplement "$TRAIN" \
  --order 563cf2ca4b4624ee6d865d270f5b79bb19e42a7e907897f595f8d8d24dc271bf
```

Transfer each final state to `amount86/ARM-SEED` beside a host
`ARM-SEED.hashes` file listing `printed.safetensors`, `training.json`,
`config.json` in that order. On the workstation verify all twelve
runs with the same preflight command omitting `--preflight`.
Inspect the states independently before proceeding. Transfer the
resulting model lock and verify its SHA-256, `LOCK`. The observer
mounts only the model, lock and `amount86-dev/inputs` as data.

```sh
python -B /code/read_amounts86.py --model /model --lock /control/models.lock \
  --pin "$LOCK" --tag "$ARM-$SEED" --data /data --out /out/run
```

Use `amount86/reads/ARM-SEED` with the corresponding host hash
list for `summary.json` then `predictions.jsonl`. Set the shell's
positional arguments to the twelve hashes of these host receipts
in run order. On the workstation reproject every region, check every
row against the blind manifest and score the authenticated results.

```sh
python3 -B -m eval.print_amounts86_study "$L" --pack "$DEV" --supplement "$TRAIN" \
  --source 678aca540c294b8eb68a99469a3f8d9dd78179d9ef922f6c0526e23842b0816a \
  --lock "$LOCK" --host "$@" > "$L/scores/amounts86.json"
```
