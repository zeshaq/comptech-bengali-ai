# Offline Gemma 4 comparison

This lab harness compares the published 31B Bangla checkpoint with the
Google 31B instruction model named on the fine-tune card. It does not open
an endpoint. Application traffic goes through AI Gateway. Document Reader
still checks the evidence and owns its own acceptance policy.

See the [matched and single-card measurements](../../results/GEMMA-GPU-20261217.md).

## Inputs and scoring

- `smoke` replays the two handoff prompts including the original wording.
- `dev` includes those two receipts with an explicit JSON-only instruction,
  plus fourteen other invented examples. Use this split for tuning.
- `date-dev` and `role-dev` repeat those 16 sources and targets. They add
  explicit instructions distinguishing issue dates from other dates and,
  in the second variant, totals from amounts tendered and returned.
- `load` repeats `dev` twenty times to measure throughput and batch latency.
  Run it immediately after `dev` to warm up the same shapes. Its 320 requests
  contain only 16 distinct examples and do not expand the accuracy sample.
- `receipts` is a frozen test of 48 invented text receipts. It covers all eight
  field-presence masks in two layouts each, plus format changes, competing
  values, noisy readings and embedded instructions. The synthetic templates
  are correlated. No OCR, private scans or Reader holdouts are involved.
- `role-test` contains [64 additional invented receipts](role_test.json)
  from a separate author. This is the one-time holdout for the optional
  whole-receipt check. Its source file and tokenized prompts are pinned.
- `field-dev` contains [32 new invented receipts](field_dev.json) used
  exclusively to develop and measure the separate parser and agreement check.
- `field-test` contains [64 fresh invented receipts](field_test.json)
  from an independent author, released after the parser rule was frozen.
- `wording` uses the existing 45 register probes once each with greedy decoding.
  It counts responses containing selected terms from two lists in `score.py`.
  Both lists may match, including copied text. These counts describe lexical
  choices only. Do not compare directly to the older four-sample probe rate.

Keep all test sets out of training, selection and prompt design. Only
`Case.prompt` reaches the tokenizer. The full case and tokenized prompt lists
are hashed separately. Choose model, settings and prompt on development data
before examining either test set.

`receipts-1` parses the entire response, rejecting fences, duplicate keys,
trailing text and nonstandard numeric constants. It requires exactly
`নম্বর`, `মোট` and `তারিখ`, each either a nonblank string or JSON null.
For every string the scorer finds a unique verbatim source quote and stores
the original reading with half-open Unicode code point offsets. There is
no punctuation, digit, Unicode or whitespace normalization. Ambiguous
quotes lack a span. Null always lacks a span. An exact receipt must end with
a stop token and match every reference including absent values. A grounded
substring can be the wrong field or only part of the right value.
`grounded` means all nonnull strings have unique spans. An all-null
answer meets this criterion even if it misses every field. Inspect
`exact_value`, `correct_null`, `false_fill`, `missing_value` and `wrong_value`
as well as `grounded`. Invalid responses score zero exact fields and still
contribute to all denominators. Never turn a correction into a new source.

## Optional whole-receipt review

[The offline check](role_review.py) keeps the entire original response or
reports a reason for review. It never fills a missing field or rewrites a
value. Its decision uses only the source text, response and stop flag.
References enter only after the decision to measure retained errors
and referrals of correct answers.

The check requires strict JSON, at least one nonnull field, a unique
span for every nonnull value and a narrow source layout. Each nonempty
line or Bengali full-stop clause must contain a single recognized role,
a delimiter and the complete predicted value. Missing roles must be null.
Repeated roles and unrecognized text trigger review. Values are limited to
40 code points. Supported shapes are receipt identifiers containing a digit,
unsigned totals marked with ৳ or টাকা, and calendar-possible day-first
dates with a four-digit year. Bengali month names are also supported.

This is an abstention experiment on plain text. It cannot authenticate a
signature, distinguish an altered source, resolve ambiguous numeric date
conventions or recognize every injected instruction. A plausible value under
a misleading label can pass. Corrected records and source images still need
independent checks. This experiment has no Reader or Gateway hook.

To reproduce the single-card check, use the environment below with only
one reserved GPU and the Comptech snapshot. Use the frozen test only
for replay, never to refine the check.

```sh
bash llm-eval/gemma/lab.sh bangla vllm 8 dev role-test --memory-fraction 0.82
python3 -B llm-eval/gemma/role_review.py "$ROLE_RUN/run" --split dev
python3 -B llm-eval/gemma/role_review.py "$ROLE_RUN/run" --split role-test
```

## Local field agreement protocol

This separate experiment compares the same source under three conditions.
No output or reference from a previous test set enters this check.

1. Score Comptech's complete raw response with the unchanged receipt scorer.
2. Run a [source-only parser](field_check.py) without model output or
   reference fields. It reads explicit labels at the start of clauses
   separated by Bengali full stops, newlines, vertical bars or semicolons.
   Values must be complete, unique, literal substrings of supported shapes.
   Unseen fields are null. The parser refers ambiguous or duplicate labels,
   suspicious instructions or edits, unsupported values and empty readings.
   The parser's candidate exists for scoring only.
3. Retain the unchanged, stopped model answer only if its strict JSON
   matches the parser on every field, including nulls. Otherwise refer
   the whole receipt. Never fill or replace a model field.

Unlike the whole-receipt check, the parser skips unrelated clauses without
recognized role or instruction cues. That choice can miss unseen labels or
malicious text. The two readings can agree on a wrong or incomplete answer.
All limitations of literal text and calendar checks still apply.

Evaluate once on a separate, independently frozen set after development.
Use one L40S, pinned Comptech FP8, eager vLLM, a 0.82 memory target, static
batches of eight, 128 generated tokens, seed 42, `EXTRACT` unchanged and
`field-dev` first. Do not tune on the assessment. Report the model's exact
count, each selective method's coverage, retained correct and wrong totals,
and the number of correct and wrong model answers referred. For agreement,
also count correct parser answers lost and parser errors prevented. Retained
precision is undefined if nothing is retained. Check whether adding the
model avoids any parser errors before justifying its cost.

Use the environment below with the Comptech snapshot and one reserved
device. For replay, set `FIELD_RUN` to the parent of the resulting `run/`
directory. The report groups counts by source category.

```sh
bash llm-eval/gemma/lab.sh bangla vllm 8 field-dev field-test --memory-fraction 0.82
python3 -B llm-eval/gemma/field_check.py "$FIELD_RUN/run" --split field-dev
python3 -B llm-eval/gemma/field_check.py "$FIELD_RUN/run" --split field-test
```

## Reproduction

Run CPU-only tests with Python 3.11 or later from the repository root.

```sh
python3 -B -m unittest discover -s llm-eval/gemma -v
```

[Snapshot pins](snapshot.py) identify both revisions and expected digests.
Stage each model in its own clean directory outside Git. Save the Hub response
from `https://huggingface.co/api/models/$REPO/revision/$REVISION?blobs=true`
as a separate manifest. The handoff downloader verifies the downloaded files.
Use only root-level JSON, safetensors and Jinja files plus optional README,
LICENSE and NOTICE. Before loading, the harness checks every model file using
the pinned manifest, SHA-256 for LFS objects and Git blob IDs otherwise.
Model repository Python and network access are disabled.

To stage fresh copies on an authorized download host, run this Bash snippet
from the repository root with about 100 GB free. Set `STAGING` to a new
absolute directory outside Git. It only reads public, pinned Hub files and
does not require credentials. Preserve the full attribution files.

```bash
set -euo pipefail
umask 077
mkdir "${STAGING:?}"
export PYTHONPATH="$PWD/llm-eval/gemma"
for checkpoint in base bangla; do
    read -r repo rev < <(python3 -c 'import sys, snapshot
print(*snapshot.CHECKPOINTS[sys.argv[1]][:2])' "$checkpoint")
    dir="$STAGING/${repo#*/}/$rev"
    manifest="$STAGING/$checkpoint.json"
    mkdir -p "$dir"
    curl -fsSL --proto '=https' --retry 5 -o "$manifest" \
        "https://huggingface.co/api/models/$repo/revision/$rev?blobs=true"
    count=2
    files=(README.md chat_template.jinja config.json generation_config.json
           model.safetensors.index.json processor_config.json tokenizer.json tokenizer_config.json)
    if [[ $checkpoint == bangla ]]; then
        count=13
        files+=(LICENSE NOTICE)
    fi
    for ((i=1; i<=count; i++)); do
        files+=("$(printf 'model-%05d-of-%05d.safetensors' "$i" "$count")")
    done
    for name in "${files[@]}"; do
        curl -fsSL --proto '=https' --retry 5 -o "$dir/$name" \
            "https://huggingface.co/$repo/resolve/$rev/$name"
    done
    python3 -c 'import sys, snapshot
from pathlib import Path
snapshot.verify(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))' \
        "$checkpoint" "$manifest" "$dir"
    (cd "$dir" && export LC_ALL=C && sha256sum -- *) > "$STAGING/$checkpoint.sha256"
done
```

On the GPU host use the pinned images in [lab.sh](lab.sh) and a clean archive
of one commit containing `llm-eval/gemma` and `gemma-ft/scripts/probe_prompts.json`.
For Transformers mount the existing PyTorch 2.8.0 lab environment at `/deps`
(Transformers 5.14.1, compressed-tensors 0.15.0, Accelerate 1.13.0).
The vLLM image contains its own dependencies. Check reservations, free memory
and compute jobs before assigning UUIDs. The launcher also takes nonblocking
per-device locks in a shared directory and refuses occupied cards. Use
absolute paths outside Git for all writes. Set `BENCHMARK_COMMIT` to the
full hash of the archived commit and set `FIRST_UUID` and `SECOND_UUID`
to the two reserved devices.

```sh
export LOCK_DIR="$HOME/bangla-eval-20261217"
export DEPS="$LOCK_DIR/deps"
export RUN_ROOT="$HOME/gemma-compare-20261217/runs"
mkdir -p -m700 "$RUN_ROOT"
export COMMIT="$BENCHMARK_COMMIT"
export MODEL_DIR="$LOCK_DIR/comptech-gemma-bangla/85e877da0194d48041fcdf91292fa55c21cb1b30"
export MANIFEST="$LOCK_DIR/0.json"
export GPU_UUIDS="$FIRST_UUID,$SECOND_UUID"
bash llm-eval/gemma/lab.sh bangla transformers 1 smoke dev
export GPU_UUIDS="$FIRST_UUID"
bash llm-eval/gemma/lab.sh bangla vllm 1 dev
# Only after measuring memory headroom
bash llm-eval/gemma/lab.sh bangla vllm 4 dev date-dev role-dev
bash llm-eval/gemma/lab.sh bangla vllm 4 dev --guided
bash llm-eval/gemma/lab.sh bangla vllm 4 dev --cuda-graphs --memory-fraction 0.82
# Sustained short-input measurements
for batch in 1 8 16; do
    bash llm-eval/gemma/lab.sh bangla vllm "$batch" dev load --memory-fraction 0.82
done
bash llm-eval/gemma/lab.sh bangla vllm 8 dev load --memory-fraction 0.82 --cuda-graphs
bash llm-eval/gemma/lab.sh bangla vllm 16 dev load
```

For the paired test reserve the same two GPUs and keep the engine, batch size
and split order identical. These paths assume both releases were staged
using the fresh-copy example above.

```sh
export GPU_UUIDS="$FIRST_UUID,$SECOND_UUID"
MODEL_DIR="$STAGING/comptech-gemma-bangla/85e877da0194d48041fcdf91292fa55c21cb1b30" \
    MANIFEST="$STAGING/bangla.json" \
    bash llm-eval/gemma/lab.sh bangla vllm 4 dev receipts wording
MODEL_DIR="$STAGING/gemma-4-31B-it/842da3794eaa0b77d5f08bae87a17459d91ff475" \
    MANIFEST="$STAGING/base.json" \
    bash llm-eval/gemma/lab.sh base vllm 4 dev receipts wording
```

vLLM uses all exposed cards for tensor parallelism, eager generation by
default and a 0.90 memory target. `--cuda-graphs` requests graph capture
for uniform decode batches. `--memory-fraction 0.82` reduces the cache
budget. These options do not change the model files or enable network
access. A private executable tmpfs allows Triton to load compiled kernels.
The development-only `--guided` flag constrains vLLM decoding to the three
keys. It cannot attest that values are supported by the source.

Each invocation makes a private run directory with a device inventory,
200 ms GPU samples and log. The `run/` child contains immutable settings,
raw batch outputs, evidence and a completion summary. Keep all these files
outside Git. For a CPU replay, supply one or more completed `run/` directories.

```sh
python3 -B llm-eval/gemma/score.py --gpu "$BASE_RUN/run" "$BANGLA_RUN/run"
```

Replay checks the current split, completeness, batch boundaries and recorded
scores. A paired replay also checks code revision, split order, case and
token hashes, decoding settings, batch size, engine options and versions,
GPU model and count. `--gpu` adds sampled memory peaks and compares the
adjacent inventories for matching image, driver and physical devices.
Generation timing includes batched inference from token IDs to generated IDs,
synchronization and host transfer. It excludes model loading, the separate
eight-token warmup, tokenization, decoding text and scoring. Rates count
generated tokens including the stop token, excluding any batch padding.
Batch latency is wall time for all inputs in that batch. Static batches
cannot predict concurrent user latency. The peak of sampled GPU memory
includes caches and runtime overhead and can miss short spikes. Transformers
also reports peak PyTorch allocation per device.
