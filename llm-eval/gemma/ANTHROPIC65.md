# External comparison on the rebalanced invented receipt text

## Separate research boundary

The owner authorized this standalone Bengali AI comparison. It sends
only the invented strings reconstructed by [the offline request
builder](anthropic65_requests.py). It is outside the private
Document Reader and Gateway application path. No user documents,
OCR output, pictures, handwriting, reference answers, tool definitions,
local file paths or application data go to the provider. Do not use
hosted responses as training labels. Do not change application grants,
treat these models as private or implement a fallback. The repository
contains no credential or network sender for this comparison.

## Plan before inference

Use [Guard 64 revision B](LINE-GUARD-B.md) and the exact same 240
detailed prompts used for unconstrained Gemma. One numbered eight-line
receipt per request in digest order, 60 source groups. Two Claude
models process every input. Alternate which goes first per page.
Use standard text calls, one user message, no prefill or system
instruction, temperature zero, output cap 128, no schema and no tools.
Compare ordinary generation only. The providers have different tokenizers,
chat templates and hosting. The API gives service-reported usage and
a finish reason. It does not supply the raw sampled token path here.

| Model | API identifier | Input / output USD per million tokens |
| --- | --- | ---: |
| Haiku 4.5 | `claude-haiku-4-5-20251001` | 1 / 5 |
| Sonnet 4.6 | `claude-sonnet-4-6` | 3 / 15 |

Use the [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/create)
and [standard model rates](https://platform.claude.com/docs/en/models/overview).
The [token counting service](https://platform.claude.com/docs/en/build-with-claude/token-counting)
estimated 1,206 input tokens per model on the longest request by
byte length. A length estimate cannot establish billed usage.
Limit the run to 480 completed calls and USD 2.50 in estimated nominal
charges. Before every paid request reserve at least 4,100 input and
128 output tokens at its rate. Charge the returned token counts.
Stop on an unexpected billable category, incomplete response,
unverified model, unaccounted prior request or exhausted budget.
Only an explicit rate-limit refusal may be retried, at most twice
after waiting. Preserve both declines as metadata. Never rerun a
completed answer or replace a wrong response.

Require a private, isolated transmitter with one fixed HTTPS host,
authenticated certificate validation, no redirects or telemetry, no
proxy or configurable destination and both request digests checked
before reading the key. Use a fresh process with no inherited custom
TLS, proxy or logging settings. Retain private, reduced one-shot
records, without transport headers or the credential. Seal the request
files, procedure, preflight and local comparison lock before generation.
Freeze both streams before inspecting any answers.

## Endpoints

The primary outcome per model is a complete source group. Require all
12 field decisions right over four related pages. Use the same
[strict scorer](line_roles_metrics.py), paired 5,000 draws of whole
groups and [CPU control](line_roles_control.py). Keep stopped, malformed,
incomplete, wrong-role and erroneous non-null decisions distinct. Only
a single text block with an ordinary end of turn can receive credit.
Never strip Markdown, guess missing keys or correct values.
Report complete groups, page and field accuracy, unique-answer recall,
false claims on absent, conflicting and duplicate evidence, reversal
and edit checks and all failure counts.

Report paired improvements and losses relative to the CPU comparator
and the two fixed local models, plus Sonnet versus Haiku. Do not select
a winner by changing a prompt, schema or subset after the test.
Report total token usage, estimated list cost and individual request
latency including transport. Keep local four-request generation time
separate. No claim about real receipts, OCR quality, live throughput,
account charges or a production route follows from this result.
