# Reproducing the single-letter withholding test

The [protocol](LETTER100.md) is at `f75c08f`, panel at `fb90945`,
[Local](train_letter100.py) at `d7dee26`, [Pooled](train_pooled100.py)
at `93b8e2e` and the [seals](seal_letter100.py) and
[scoring](../../eval/print_letter100_study.py) at `7aa2f08`. Use
a private lab outside the repository. Keep images, text, parameters,
coordinates and all individual observations there.

First reproduce the [panel](../../eval/PANEL100.md) with both worker
counts. Compare each summary and anonymous manifest against that
table. Use its training summary digest for `TRAIN_PANEL` and the
three input digests for `TRAIN_INPUTS`, `FIT_INPUTS` and `DEV_INPUTS`.
Keep the [original six OCR controls and two checkers](VERIFY96-RUN.md)
frozen. No network or accelerator is needed.

## Runtime and identities

Run commands from the repository root in Bash. Use `python3` for the
study 96 image runtime with Pillow 10.2.0 and NumPy 2.5.5. Use `M` for
the four-thread CPU model environment with PyTorch 2.6.0+cu124,
Pillow 12.3.0, NumPy 2.5.1, safetensors 0.8.0, SciPy 1.18.0 and
scikit-learn 1.9.0. Both use Python 3.12.3. Keep both OCR
families and their three seeds ordered as specified below.
The original two observer programs use `-B` for their sibling imports.

| Check | SHA-256 |
| --- | --- |
| Study 96 pair (`PAIR`) | `f7b6009d1c9e340e4dbda97c0208273acfc3673df2e9aecb0e7c07d960848a7c` |
| Analysis code (`SOURCE`) | `0600431c9a5194a95d1c86cf164cd09312a8330998e25f287f5f31e07417f02b` |
| Training arrays | `5a7b4de76e62ff33993a59f97c674eaf6830bf3b4d9b43accc0edaede33ce760` |
| Independent panel pixels and boxes | `0d855031a8c98e8b4c5c9c92a6b4bdc1b481d486932c86f8a0c76babd838c950` |
| Independent panel identities | `936f4253ad32266016bef19dad260c6a0ddb69ea0fc75e6f7203452bebc20e38` |

The panel checker regenerated all 51,072 input images and 51,200
word boxes. It matched every one of the 12,288 training centers.
The letters occurred at frames 31–95 of 128. The panel tests
substitutions at both ends of a centered string. It does not test
substitutions at the edges of a crop.

```sh
set -euo pipefail
set -C
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
P=finetune/printed_words
F="$L/verify96/models"
Q="$L/panel100"
W="$L/letter100"
mkdir "$W" "$W"/{arrays,fit,dev,models,controls,launches}
test "$(python3 -B -c 'from eval.print_letter100_study import source_pin;print(source_pin())')" = "$SOURCE"
train=$(python3 -B -m eval.print_letter100_prepare train "$Q/train/inputs" \
    "$TRAIN_INPUTS" "$W/arrays/train" --panel "$TRAIN_PANEL")
a=$("$M" -IB "$P/train_letter100.py" train "$W/arrays/train" "$train" "$W/models/local")
b=$("$M" -IB "$P/train_pooled100.py" train "$W/arrays/train" "$train" "$F" "$W/models/pooled")
models=$("$M" -IB "$P/seal_letter100.py" "$W" "$F" train "$train" "$a" "$b")
```

Each program prints a digest for its new file. The two fits can
run on separate four-core sets. Use fresh outputs. Timing is part
of the receipts, so each execution must bind its own digests.

## Fit and lock before development

The launch function records the time before running the process.
The original observers timestamp their reads after inspecting
the images. Retain both times. The arrays and model receipts bind
the input order and bytes. Fit has no training targets. No development
input is processed by the observers until both cutoffs have been
sealed and verified.

```sh
record_launch() {
    test "$(sha256sum "$2" | cut -c1-64)" = "$3"
    printf "%s %s\n" "$(date -u +%Y-%m-%dT%H:%M:%S.%6NZ)" "$3" >"$W/launches/$1"
}
prepare_and_score() {
    stage=$1
    label="$W/arrays/$stage"
    record_launch "prepare-$stage" "$3" "$4"
    arrays=$(python3 -B -m eval.print_letter100_prepare "$stage" "$Q/$stage/inputs" "$2" "$label")
    record_launch "local-$stage" "$3" "$4"
    x=$("$M" -IB "$P/train_letter100.py" score "$label" "$arrays" \
        "$W/models/local" "$a" "$W/$stage/local")
    record_launch "pooled-$stage" "$3" "$4"
    y=$("$M" -IB "$P/train_pooled100.py" "$stage" "$label" "$arrays" "$F" \
        "$W/models/pooled" "$b" "$W/$stage/pooled")
}
study() { python3 -B -m eval.print_letter100_study "$L" "$@"; }
prepare_and_score fit "$FIT_INPUTS" "$W/models/models.lock" "$models"
fit=$("$M" -IB "$P/seal_letter100.py" "$W" "$F" fit "$arrays" "$x" "$y" "$models")
cuts=$(study cutoff "$fit" "$SOURCE")
test "$(study verify "$cuts" "$SOURCE")" = "$cuts"
prepare_and_score dev "$DEV_INPUTS" "$W/cutoffs.json" "$cuts"
dev=$("$M" -IB "$P/seal_letter100.py" "$W" "$F" dev "$arrays" "$x" "$y" "$models" "$cuts")
```

## Observe all original readers and freeze

Require equal normalized bytes from the two preparation programs.
Record the raw agreements and disagreements before withholding
any offer. Keep the six controls ordered by family and then by seed.
The last command is the first scoring step to read the new development
references.

```sh
images="$Q/dev/inputs"
record_launch prepare-legacy "$W/cutoffs.json" "$cuts"
legacy=$(python3 -B -m eval.print_verify96_prepare dev "$images" "$DEV_INPUTS" "$W/dev96")
cmp "$W/arrays/dev/bands.u8" "$W/dev96/bands.u8"
record_launch learned "$W/cutoffs.json" "$cuts"
learned=$("$M" -B "$P/read_verify96.py" "$images" "$W/dev96" "$legacy" "$F" "$PAIR" "$W/learned")
pins=()
for tag in marks-1217 marks-1218 marks-1219 joint-1217 joint-1218 joint-1219
do
    record_launch "$tag" "$W/cutoffs.json" "$cuts"
    next=$("$M" -B "$P/read_control96.py" --model "$L/amount86/$tag" \
        --lock "$L/amount86/models.lock" --tag "$tag" --data "$images" \
        --pin "$DEV_INPUTS" --out "$W/controls/$tag")
    pins+=("$next")
done
index=$(study freeze "$cuts" "$dev" "$learned" "$legacy" "$SOURCE" "${pins[@]}")
study score "$index"
```

Check the complete paired interval and the veto, lost offer,
corroboration, recovery and error totals independently. The performance
checks in the resulting `scores/letter100.json` do not certify this
separate audit or authorize a release.

For the descriptive agreement check on the original sealed run,
use `python3 -B -m eval.print_letter100_agreement "$L"` after
scoring. Its input is the original aggregate digest. Count each
offered image once even when all six OCR streams agree. Only then
count distinct source groups. This check is separate from the
prespecified decision.
