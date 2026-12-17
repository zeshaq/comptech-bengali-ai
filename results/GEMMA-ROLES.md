# Can Gemma distinguish who or what a value describes?

## Prospective comparison · 17 December 2026

Two [pinned Gemma packages](GEMMA-GPU-20261217.md) previously copied
genuine quotations from the [wrong field](RECEIPT-CHAIN.md). This
study asks whether explicit field definitions and line citations help
on **new** invented receipts. It uses clean text with no OCR or image
evidence. No customer documents, Gateway traffic or model training.

The [new generator](../llm-eval/gemma/ROLE-PAIRS.md) and
[prompt author](../llm-eval/gemma/role_prompts.py) worked independently.
The prompt variants were fixed at `f982ab6` before viewing any source
wording. Test material is excluded from further prompt selection,
training, threshold setting and model choice. The source, labels and
generated answers remain private. Each document is a separate request.

* **Original** uses the earlier EXTRACT instructions and three string
  or null values. **Roles** adds explicit instructions about the current
  receipt number, grand total with units, issue date, absent or conflicting
  labels and repeated values. The output schema is unchanged.
* **Cited** adds one-based line numbers in front of unchanged source
  lines. A non-null field requires an object with the exact value under
  `মান` and the line number under `লাইন`. A missing value is a direct
  null. This changes the input format, output schema and task difficulty.
* **Parser** applies the unchanged [conservative extractor](../llm-eval/gemma/field_check.py)
  without seeing any model result. Report referrals in all denominators.

### Scoring

The primary comparison for each model is **roles minus original on
complete pairs** among the 96 core pairs. Both members must stop,
parse and match all three fields, preserving every character exactly.
Compare the two models on every prompt. Evaluate the 16 conflict pairs
and 16 repeated-value pairs separately. The two-document unit gives
credit only when the response follows the change.

The [metrics](../llm-eval/gemma/role_metrics.py) also score linked
answers. Each non-null value must have exactly one literal occurrence
on the cited line, or exactly one in the document for uncited modes.
The resulting line and half-open code point span must be one of the
reference field's complete locations. Matching a shorter substring,
the right amount with the wrong role or the right text on the wrong
line fails this check. A proper null requires no span. The first two
modes' locations are computed after generation. They cannot show
native citation ability. On repeated target literals either occurrence
is valid evidence. Count first and later citations separately to check
the instruction to use the first occurrence. An all-null document can
satisfy the linked outcome with no citations.

Report failures to stop, schema failures, omissions, wrong values,
invented fills, exact targets and both endpoints linked. Invalid or
capped outputs receive no correctness credit, including for nulls.
Track those separately from false fills. A quoted error may be a
partial span. Count all 30 withdrawals separately, because the literal
survives on the page. Use 2,000 resamples of 96 complete pairs, with
Python seed 1217 and nearest-rank 2.5% and 97.5% bounds on the signed
change in percentage points. These descriptive ranges apply only to
these invented pairs.

### Execution

Use the [two-device procedure](../llm-eval/gemma/receipt_lab.sh) with
the [role launcher](../llm-eval/gemma/role_lab.sh) and [blind runner](../llm-eval/gemma/role_run.py)
at `7431a7a`. Launch Google then Comptech, separate network-disabled
containers on the same two reserved L40S cards. Use only the six pinned
Python modules, the validated snapshot and its manifest, and the single
anonymous input file. Argument two of the launcher is the SHA-256 of the
blind input file. The runner builds the full prompts from those texts.
Raw answers stay on private storage. The source
reference generator and scorers stay off the inference host.

Use the pinned vLLM image, eager BF16, tensor parallel degree two, greedy
decoding, seed 42, maximum context 1,024, 128 generated tokens and four
documents per batch. Disable repository code, prefix caching, guided
generation and thinking. Rotate the three prompt conditions on the
same group of four consecutive documents. Time warm generation per
batch. Record cold load and warmup separately. Sample actual free
GPU memory throughout, independently of Torch allocator counters.

Both tokenizer-only CPU preflights produced identical prompt tokens
for the 768 requests per model. Lengths ranged from 181 to 440 tokens,
255,622 in all. Keep the unmodified baseline comparable with this
specific simultaneous benchmark. Earlier text trials used different
inputs and batch layouts.

| Evidence | SHA-256 |
| --- | --- |
| Blind texts | `a369332458c2a76fa82d93336ba70c2a1ea2b149910dc4836a36cc3b2a8a5470` |
| All prompt strings | `497e4f2b63ae904fef23e96d12c49284e41f457c2ba87e86e86ed153dd53a900` |
| Input token IDs | `758b9727886f7dc5f59c37ab59c2939f72d33c932ce98f8bf3146b9645f020ce` |

Run the [CPU verifier](../llm-eval/gemma/role_study.py) with Python 3.12.3.
For each model, transfer the config, summary and answer files under
`RUNS/base` and `RUNS/bangla` with the corresponding inventory, GPU log
and image record. Verify transfer hashes independently. The lock binds
the submissions and implementation, not the authenticity of a remote host.

```sh
umask 077
S=llm-eval/gemma/role_study.py
python3 -B "$S" seal "$STAGE" "$RUNS"
# Record the printed digest as PIN before starting model inference.
python3 -B "$S" score "$STAGE" "$RUNS" --pin "$PIN"
```
