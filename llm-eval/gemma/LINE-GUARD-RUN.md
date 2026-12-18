# Receipt selection under a JSON constraint

Freeze this comparison before either checkpoint sees the [rebalanced source pages](LINE-GUARD-B.md).
Both prompts, both models and both decoders run on every page. Use the
same eight numbered lines, role and withholding instructions and
[scoring rules](line_roles_metrics.py) throughout. This is a development
comparison. No production parser, service, decoder default or OCR changes.

## Inputs, decoding and measurement

[Generate](line_guard_run.py) from the verified Google and Comptech
[snapshots](snapshot.py) in that order. Both run on the same reserved
pair of L40S cards in separate offline vLLM processes. Use the [isolated
runner](line_guard_lab.sh), fixed image, eager tensor parallel execution,
thinking off, greedy sampling, seed 42, 128 new tokens and no prefix
caching. Load locally, with no supplied model code. Each decoder gets
the same unrelated warmup greeting, capped at eight tokens.

One decoder uses ordinary generation. The other requests the installed
runtime's structured JSON generation with three required Bengali keys
in identifier, total, date order and no other properties. Permit 1–8
or null independently at each key. Do not specify eligible line numbers
per page or field. This is a change to the token search. It can affect
key order, whitespace, termination and later choices. The separate
strict parser remains authoritative, even if a decoder accepts an
integral float. No retries, extraction from code fences or postprocessing.
Retain each token path for independent CPU replay of the answer bytes.

Treat each block of four consecutive pages in ascending text-digest
order as one batch. Number the four settings 0 through 3 in order
brief free, brief constrained, detailed free, detailed constrained.
For successive batches cycle through 0132, 1203, 2310, 3021. Within
blocks each setting occupies each position 15 times and follows each
other setting 15 times. This balance excludes transitions across
blocks. Each checkpoint has 240 timed calls of four requests. Time
the generation call including request construction and dispatch.
Keep loading, warmup, prompt encoding and answer decoding separate.
Report total generation time, request and output token rates, nearest
rank batch median and p95 within each setting. Track external GPU
samples every 200 ms. Check the pre-run inventory and realized sampling
coverage. Sampling may miss peaks. Generation lengths can differ.
The batch schedule and two consecutive model processes limit speed claims.

## Score and replay

The primary contrasts are constrained minus free complete groups, one
per model and prompt, as in the source plan. Count all 60 groups and
5,000 paired draws. Report all four estimates, without choosing a winner.
For each true role track transitions between invalid, correct, omitted,
wrong line and false claim. In particular distinguish newly valid but
incorrect answers from actual losses of correct abstentions. Report
the same strict outcomes and group contrasts for the fixed CPU control.
No constrained model receives CPU decisions, reference data or selectors.

Before inference run both tokenizers in the isolated CPU container.
Print one line per checkpoint containing the decimal count, SHA-256 of
the canonical scheduled texts, digest of the token sequences, minimum,
maximum and sum of prompt lengths, separated by spaces. Both lists
must match. In a fresh private folder save these as `base.preflight`
and `bangla.preflight`. With the original private paths set in the shell
one can verify the plan, then score the two sealed directories.

```sh
cd llm-eval/gemma
umask 077
python3 -B -m unittest discover -p 'test_line_guard*.py'
python3 -B line_guard_study.py seal "$LAB/guard64b" "$LAB/text64b"
# Supply the printed digest only after both GPU and CPU runs.
python3 -B line_guard_study.py score "$LAB/guard64b" "$LAB/text64b" --pin "$PIN"
```

Use the [launcher](line_guard_lab.sh) with the checkpoint key and
the blind page digest as arguments. The required environment variables
name the existing reservation folder, fresh run root, model snapshot,
manifest, GPU pair and blind pages file. Copy only image, inventory
and memory CSVs and the three files from the run subfolder into each
private model folder. Retain the host SHA-256 list in the order in
[the verifier](line_guard_study.py), using the six basenames. In a
separate offline CPU process run [the decoding check](line_guard_token_check.py)
against that tokenizer with `--model`, `--config`, `--answers` and
`--inputs`. Retain its stdout and the host hashes beside the model
folder with suffixes `.replay` and `.hashes`. Never publish the raw
paths, input strings, output tokens or answers.
