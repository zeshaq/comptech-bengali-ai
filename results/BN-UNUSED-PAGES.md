# Seven unused BN-HTRd pages

**The v1 adapters did not show a consistent gain on unused writing.**
Both subsets, the seven arms and their order were frozen before inference.
Keep these images, references and readings out of training, prompt choice
and model selection.

## Results · 17 December 2026

Two previously unused writer folders yielded 109 lines with 2,565
grapheme clusters and 201 conjuncts. The stricter subset removes lines
with shared wording or source concerns as defined below. Its 75 lines
contain 1,886 graphemes and 146 conjuncts. The strict columns rescore the
same predictions. Each run used the same reserved L40S. All seven read
all 109 inputs. None returned an empty answer or hit the decoder cap.

| Parent and training | Exact / 109 | Edits | GER | Conjuncts / 201 | Strict exact / 75 | Strict edits | Strict GER | Strict conjuncts / 146 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base stock | 38 | 317 | 12.36% | 166 | 19 | 264 | 14.00% | 117 |
| v1 stock | 74 | 95 | 3.70% | 187 | 44 | 83 | 4.40% | 132 |
| Base text | 49 | 265 | 10.33% | 164 | 23 | 229 | 12.14% | 113 |
| v1 text | 71 | 94 | 3.66% | 186 | 40 | 88 | 4.67% | 131 |
| Base fields | 47 | 279 | 10.88% | 168 | 23 | 244 | 12.94% | 117 |
| v1 fields | 72 | 96 | 3.74% | 188 | 41 | 88 | 4.67% | 133 |
| Base text + vision | 50 | 263 | 10.25% | 168 | 24 | 227 | 12.04% | 118 |

Exactness uses the project handwriting normalization. An independent
recalculation matched all 42 combinations of model, folder and subset.
Punctuation spacing accounts for all 27 additional normalized matches
on the stock printed base (11 raw to 38 normalized). On the strict
subset it rose from four to 19. The other six arms retained the same
exact counts with and without normalization.

Each adapter used the full split. See [text-only training](OCR-VERIFIED-TRAINING.md),
[printed fields](OCR-FIELD-CONTRAST.md) and [visual attention](OCR-VISION-TRAINING.md).
The v1 text adapter gained one edit overall but lost three exact lines.
The strict view reverses even that small edit advantage. For the
base parent, adding visual attention to text reduced errors in A by
nine and increased them in B by seven. The [development gains](OCR-VISION-TRAINING.md)
were much larger. Neither folder represents a population of writers.

| Arm in run order | Edits A / 607 | Edits B / 1,958 | Strict A / 513 | Strict B / 1,373 | Code point edits / 4,121 | Strict / 3,037 | Warm seconds | Allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base stock | 64 | 253 | 61 | 203 | 448 | 369 | 7.27 | 2,341 |
| v1 stock | 23 | 72 | 23 | 60 | 129 | 116 | 8.12 | 2,371 |
| Base text | 52 | 213 | 52 | 177 | 379 | 324 | 7.20 | 2,339 |
| v1 text | 23 | 71 | 23 | 65 | 128 | 121 | 8.07 | 2,369 |
| Base fields | 52 | 227 | 51 | 193 | 409 | 353 | 7.22 | 2,339 |
| v1 fields | 21 | 75 | 21 | 67 | 128 | 119 | 8.22 | 2,369 |
| Base text + vision | 43 | 220 | 43 | 184 | 363 | 308 | 8.35 | 2,339 |

The first four edit columns count graphemes. Warm timing covers all
109 inputs, including processing and decoding. Training time, startup
and model loading are separate. These were single runs on a shared host.
The private seven-arm lock SHA-256 was
`b687279ca59bb3af9efbfb1c85f75f60f988796fb662343bb0e9f6400a73ec16`.
All five adapter hashes matched a second local copy, the training reports
and independent source-device measurements. Full references remained on
the workstation. Only anonymous unlabelled crops were staged for inference.

## What is fresh

The [source audit](BN-CROP-AUDIT.md) covered 760 physical pages represented
by training, validation or scored lines. The local [BN-HTRd v4 archive](https://doi.org/10.17632/743k6dm543.4)
by Md Ataur Rahman et al. contains 782 canonical scans across 150 numeric
writer folders. The data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Here we reconstruct line crops, anonymize filenames, join word labels
and define a wording subset. Keep attribution with derived data.

* Exclude all 655 original training pages, 34 validation pages and 75
  reserved pages. All 75 contributed historical line or word samples.
  Of their writer folders, 65 occur in training and four in validation.
  Account for the shifted physical sources too. These checks leave 16
  scans in five folders. Requiring the entire folder to be absent from
  all three historical splits leaves **seven scans in two folders**.
* Check numeric aliases and directory case. Neither folder's numeric
  prefix occurs in another workbook. Use the active worksheet with the
  original builder's XML fallback for a malformed historical workbook.
  Filtering the eight known shifts reproduces both verified SFT hashes.
* A single scan in folder A had annotations but lacked supplied line
  JPEGs. Reconstruct its 22 lines with the existing normalized box
  projection and OpenCV default JPEG encoder. Folder B used lowercase
  `lines/`. Each of its 87 supplied JPEGs matched only its named scan
  byte for byte when projected against all six scans in that folder.
  Across all seven pages the XML and normalized box edges agree within
  0.0025 pixel in top-to-bottom order.
* The canonical scans are distinct by bytes and decoded grayscale.
  The 109 crops are likewise distinct and match none of the 14,988
  preceding training, validation and reserved line or word images.
  As an alignment check, match every supplied word patch against its
  resized full scan by normalized correlation. Require a peak of at
  least 0.70 with its center inside the annotated line. At least one
  patch passed on every line, 667 of 734 overall. Scales were estimated
  from source pixels before inference. This does not certify each label.
  Adjacent line rectangles sometimes overlap.

## Prespecified views

Build references with `build_bnht_rd_sft.norm` on words joined by numeric
ordinal. A source XML flag marks one reconstructed line at the scan edge.
A second line has a missing word ordinal and no corresponding word image
or label. Leave both in the full set. Neither survives the strict rule.

For the wording guard, use `hw_score.hn` after the builder normalization,
replace Unicode punctuation categories with spaces, split on whitespace
and keep digit scripts distinct. Within each page concatenate lines by
numeric index. Index every one- through five-token sequence. Use original
train/validation labels including quarantined lines, the full workbooks
for named and physical pages including all 75 reserved pages, and the
historical handwriting and v2 training/validation manifests. Treat
individual items outside the page inventories as separate sequences.
A supplementary check on the 512 field-training controls and 3,498
original BPS training/development labels added no exclusions.

Exclude empty token sequences and lines with nonconsecutive word indices.
Exclude a line shorter than five tokens when the entire sequence occurs
in the historical index. Exclude every line touched by any matching
five-token window, including across adjacent lines on either side.
Of 109 lines, 25 match a prior line exactly under handwriting scoring
normalization. The strict view retains 75 lines on five pages, including
17 with at least three conjuncts. Other short phrases can still recur.

| View | Lines | Code points | Grapheme clusters | Conjuncts |
| --- | ---: | ---: | ---: | ---: |
| All A | 22 | 956 | 607 | 49 |
| All B | 87 | 3,165 | 1,958 | 152 |
| All pooled | 109 | 4,121 | 2,565 | 201 |
| Strict A | 17 | 806 | 513 | 40 |
| Strict B | 58 | 2,231 | 1,373 | 106 |
| Strict pooled | 75 | 3,037 | 1,886 | 146 |

The two folders are proxies for writers. They cannot establish population
performance or prove distinct identities. The data show separation from
documented local training and evaluation. Unknown pretraining exposure
remains possible. v1 descendants retain v1's training history. Compare
each adapter with its own stock parent and keep both folder results.
There is no resampling claim from two folders.

## Reproduction and lock

Use Python 3.12, openpyxl 3.1.5, NumPy 2.5.5 and OpenCV 5.1.0.
[Preparation](../eval/bn_unused.py) checks 16,767 source files and requires
a new private directory. It sorts anonymized crops by content SHA-256.
Only `inputs/` can move to the isolated inference job. Keep `refs.json`,
`audit.json`, `lock.json` and all model outputs private.

| SHA-256 input | Digest |
| --- | --- |
| Source inventory, sorted relative path to file digest | `61bb46600725d33ada8cce99dfe5ef0ddf9b5364b053ea0739a94f743d78074a` |
| Full line IDs, compact sorted JSON array | `debd288bdb3effab40e18350d1846753315b13acb67123ce1302b1af258dd73f` |
| Strict line IDs, same encoding | `45766681eafe3213438387a7e7807056c9b78065c73c02f4e9d3f72329c705df` |
| Blind manifest bytes | `4c429e06d57cac176eeb4f5666319d496c358d50dbf3c5b3520efd23e5dccb09` |
| Benchmark input digest | `97d3be8f1f888071db097315a6137884423d781904df407d40b5f96ccf010189` |
| Ordered local references with flags | `f40dcdae02abc3071def44980c088f67a35bff209b7a2bf1e071052083cb269b` |

Use the final two-epoch reports and independently computed
`adapter.safetensors` SHA-256 values. The [lock and scorer](../eval/bn_unused_score.py)
check parents, recipes, data, scripts, completion and distinct adapter
digests. Training devices can differ. Use one scheduled L40S UUID for
all inference and review the complete private lock and its printed
digest before the first stock run.

```sh
umask 077
python3 -B eval/bn_unused.py "$DATA_ROOT" "$STUDY"
python3 -B eval/bn_unused_score.py lock "$STUDY" --gpu "$GPU_UUID" \
  --adapter paired10-base-full "$PAIRED_BASE" "$PAIRED_BASE_SHA" \
  --adapter paired10-v1-full "$PAIRED_V1" "$PAIRED_V1_SHA" \
  --adapter fields11-base-full "$FIELDS_BASE" "$FIELDS_BASE_SHA" \
  --adapter fields11-v1-full "$FIELDS_V1" "$FIELDS_V1_SHA" \
  --adapter vision12-base-full "$VISION_BASE" "$VISION_BASE_SHA"
```

Run the [stock benchmark](../scripts/bench_ocr.py) for `base` then `v1`.
Then run the [adapter entry point](../finetune/ocr_adapter/predict.py)
in the five-tag order above. Use each tag as its output directory
under a fresh runs root. Load a fresh process and the matching parent
per arm. Use `OCR:`, greedy BF16, ordinary dynamic cache, seed 42,
batch eight, a 256-token cap, PyTorch 2.8.0+cu128, Transformers 5.14.1
and SDPA on both paths. Process the same 109 images each time. The
strict view is a slice of those outputs. Keep both snapshots and
derivatives offline under the [model policy](../docs/MODEL-OPERATIONS.md).

```sh
python3 -B eval/bn_unused_score.py score "$STUDY" "$RUNS" --lock-sha "$REVIEWED_SHA"
```

The scorer checks increasing benchmark timestamps after lock creation,
input identity, complete rows, batches, runtime and hardware. It reports
aggregate exact lines, empty answers, decoder caps, grapheme and code
point edits, conjunct recall, timing, throughput and peak memory. Apply
`hw_score.hn` to each side for scoring with the project grapheme and
alignment rules. Preserve capped answers in full. Source flags are
separate from decoder caps. Use process exit to discard an adapter merge.
