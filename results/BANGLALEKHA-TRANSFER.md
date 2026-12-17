# Prospective handwritten numeral transfer check, 17 December 2026

**Preparation only.** The image set and scoring rules are fixed. The
text-attention-only trainers at `71cd1bb` (blank controls) and `5237448`
(printed fields) must match the archived script hashes and parameter
count. Exclude any visual-attention extensions. The
[adapter lock](../eval/banglalekha_transfer_pins.json) must contain four
reviewed final checkpoint digests before inference. This protocol has no
model results.

Do short printed fields in training improve exact Bengali readings of
ordinary, faint and small handwritten numerals? Compare the fields arm with
its equal-step full-data control separately for each parent. Keep both
parents and every final adapter regardless of the development results.
Do not use these forms to select a checkpoint, change the prompt, tune
preprocessing, train a model or approve a release.

## Source and selection

The source is Nabeel Mohammed, Sifat Momen, Anowarul Abedin, Mithun Biswas,
Rafiqul Islam, Gautam Shom and Md. Shopon's [BanglaLekha-Isolated v2](https://doi.org/10.17632/hf6sf8zrkc.2),
published on [Mendeley Data](https://data.mendeley.com/datasets/hf6sf8zrkc/2/files/ffe73a3a-5999-4ad2-970f-3e14c141cdb1)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Biswas et al., Table 1 and Figure 2](https://arxiv.org/pdf/1703.10661#page=3)
map folders 51 through 60 to ০১২৩৪৫৬৭৮৯. Read only these ten classes.
Use form prefixes in memory to group files, without exporting them or
consulting spreadsheets. A form is a proxy for a writer. Writer identity
across datasets and pretraining overlap are unknown.

Reuse the [original inventory](../eval/banglalekha.py) of 19,748 numeral
images. Its ordered content hashes and duplicate-pixel exclusion yield
1,875 complete eligible forms. Skip the first 800 allocated to the
[earlier study](BANGLALEKHA-NUMERALS.md). Take ranks 801–1,050 for singles
and 1,051–1,300 for four-digit composites. Leave the final 575 unused.
The inventory digest, ordered selection, anonymous manifest and pairing
are checked independently by the [probe](../eval/banglalekha_transfer.py).

| SHA-256 commitment | Digest |
| --- | --- |
| Sorted form fingerprints | `673727ced303058326b15a665fc6628556f1e1884830cfa35500a56b737dff12` |
| Selected 500 × 10 ordered source file hashes | `8dcc1b4299bc8f6268f524a8f69f6f01b1047891ac5740774152b3164e530692` |
| Anonymous manifest bytes | `779ea80dcdf9b585ecd8887ce7c54d6b4214a5f3eecd7b1b4fd8d173cb347036` |
| Ordered tuples of form index, view, reference and PNG hash | `74e62d9bc78458f3725c0e1ff9f3d5c054c599bc28c33b9362256bf0c9794704` |

Seed 20261217 generates 25 shuffled permutations for singles and 25
triples of distinct nonzero offsets modulo ten for composites. Exclude
the earlier generator's offsets. Each triple uses every starting digit
in shuffled order. All 250 composites are distinct, use four different
glyphs from one form and differ from the earlier generated strings. Each
digit occurs 25 times per position, including 25 leading zeroes among
the composites. The 500 forms supply 1,250 distinct source glyphs. Repeated
digits, touching strokes and actual document context are outside this test.

## Matched views

Each form supplies one reference and three grayscale PNGs on white
96 × 96 or 312 × 96 canvases. Centers start at (48, 48) and advance
72 pixels horizontally. Do not recrop or rescale the final canvas.

* **Normal** uses the earlier rendering. Invert each glyph and fit it
  proportionally into a 64 × 64 box with Lanczos resampling.
* **Faint** maps every normal intensity `v` to
  `255 - ((255 - v) * 48 + 127) // 255`. This keeps white at 255 and
  uses the same maximum ink opacity as the [printed probe](../eval/field_contrast.py).
* **Small** fits each inverted source directly into a 32 × 32 box at the
  original center and full contrast.

Only anonymous hash-named PNGs and an ordered manifest of image hashes,
filenames and matching opaque IDs go to inference. Rebuild references on
the scoring machine. Each of the first 496 forms shares a batch with the
same seven other forms and keeps its position in all three views.
Shuffle whole batches with seed 20261218. For the last four forms rotate
the views across one full and one partial batch, with every view in that
last batch. These four forms have different batch contexts. Use this
identical order of 188 batches for every arm.

## Six fixed arms

Use stock printed base at `1429249a4aff1455812af052e58701cf2462684c`
and stock handwriting v1 at `89dff80b34cb7c70e914d75deb67d3ab414a3c02`
from the [pinned runner](../scripts/bench_ocr.py). For each parent, also
use both final [full-data LoRAs](../finetune/ocr_adapter/README.md).

| Suffix | BN lines | BPS lines | Empty controls | Printed fields | Updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| `-full` | 11,936 | 3,044 | 512 | 0 | 3,874 |
| `-fields` | 11,936 | 3,044 | 256 | 256 | 3,874 |

Both recipes use 15,492 examples, two epochs, seed 1217, rank 16, batch
eight and the same learning-rate schedule. The intervention adds printed
positives and removes half the blanks. It also changes token weights.
This design cannot identify the separate effects of these changes.

Run the six arms in order `base`, `v1`, `base-full`, `base-fields`,
`v1-full`, `v1-fields`. Use fresh network-disabled containers on the same
reserved L40S. Use PyTorch 2.8.0+cu128, Transformers 5.14.1, BF16, SDPA,
the ordinary dynamic cache, seed 42, greedy `OCR:`, at most 256 generated
tokens and batch eight. Preserve untrimmed answers privately. Record warm
image throughput, batch p95 and peak allocated and reserved allocator
memory. A single pass per arm describes runtime under shared host load.

## Outcomes

Report the 250 forms per length and view separately. The primary measure
is the count whose entire answer matches the Bengali reference after
outer whitespace removal. Include untrimmed exact counts and total
codepoint edits. No punctuation or internal whitespace is removed.

Map only ASCII digits to Bengali for the secondary value check. Preserve
order and leading zeroes. A value error is any failure to return that
digit sequence. Separate wrong digit-only strings, malformed nonempty
answers and empty answers. Count exact deletion of the initial zero when
the mapped output equals the last three digits of a leading-zero
composite. Show that count and both exact and mapped matches out of 25.
Report cap hits independently because they can overlap other outcomes.

For each arm compare faint and small to normal within form. Count every
loss of a normal-exact reading, including script-only changes, wrong
digits, malformed answers and omissions. Show gains too. For each parent,
compare fields with full within view and length. Report both variants
against stock as secondary comparisons. For exact and mapped success
report paired gains, losses, candidate minus control percentage points and
descriptive 95% percentile intervals from 2,000 paired form resamples
(seed 1217). Also count new and resolved errors. The 1,500 views represent
500 forms. Treat intervals as descriptive across the multiple comparisons.

## Reproduction and lock

Use Python 3.12.3 and Pillow 10.2.0. Set `IMAGES` to the source Images
directory. Keep `PRIVATE` and a new `INPUT` directory outside version
control. Two independent renders matched byte for byte. Separate checks
verified the selected source glyphs, geometry and pixel values of every
view.

```sh
umask 077
python3 -B -m unittest discover -s eval -p 'test_banglalekha*.py'
python3 -B eval/banglalekha_transfer.py prepare "$IMAGES" "$INPUT"
python3 -B eval/banglalekha_transfer.py check-input "$INPUT"
```

Collect the four private `training.json` reports and separate `sha256sum`
digests of each final `adapter.safetensors` from the training host. Keep
the checkpoints on that host. Verify the parent, data manifests, schedule,
completed epochs, blank targets and agreement of each pair of hashes.
These checks detect mistakes within a trusted workflow.

```sh
check_transfer_adapters() {
  python3 -B eval/banglalekha_transfer.py check-adapters "$@" \
    --base-full "$BASE_FULL_REPORT" "$BASE_FULL_SHA" \
    --base-fields "$BASE_FIELDS_REPORT" "$BASE_FIELDS_SHA" \
    --v1-full "$V1_FULL_REPORT" "$V1_FULL_SHA" \
    --v1-fields "$V1_FIELDS_REPORT" "$V1_FIELDS_SHA"
}
check_transfer_adapters > "$PRIVATE/proposed.json"
```

Review the four distinct digests and commit them to
`eval/banglalekha_transfer_pins.json` before predicting anything.
Run `check_transfer_adapters --require-lock` and require success.
Follow the [reserved-device procedure](../docs/OCR-BENCH.md) with the
[adapter commands](../finetune/ocr_adapter/README.md). Use the exact
parent via `--model` and a fresh output per arm. Leave all training and
other evaluation data unmounted. Return only the private run directories
to the scoring machine. The scorer requires all six arms in one call.

```sh
python3 -B eval/banglalekha_transfer.py compare "$INPUT" \
  --base "$BASE" --v1 "$V1" \
  --base-full "$BASE_FULL" --base-fields "$BASE_FIELDS" \
  --v1-full "$V1_FULL" --v1-fields "$V1_FIELDS" > "$PRIVATE/aggregate.json"
```
