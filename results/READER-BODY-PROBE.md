# Reader request compatibility · 17 December 2026

**The input formats can agree. The current OCR answers still lack the
evidence Reader requires.** [This offline probe](../eval/reader_body_probe.py)
compares Reader `614b730` and Gateway `de75435d9a`. It complements the
[earlier text-route drill](reader-gateway.md). The example settings have
no Reader policy. These are direct parser, preparation and counter checks
with temporary in-memory fixture approvals. They establish no access,
network connectivity, authenticated trace or record retention.

## Results

* Reconstructed six prepared pages and 28 ordered crops with Reader's
  pinned layout check for each of two sample identities. Only input
  compatibility was tested on these holdouts. No inference, prompt tuning
  or text scoring used them.
* With 32-digit lowercase hex trace IDs, the dedicated body parser refused
  all 68 `scripted-ocr` payloads (403). Changing only the model name to
  Gateway's synthetic test name and matching each exact PNG digest and
  version key allowed all 68 through preparation. The other caller's
  identity failed every time (403). Full-page approval alone failed all
  56 crop checks (400).
* Every prepared attempt preserved its caller metadata, including the
  two trace IDs, version and crop index where applicable. All 68 generated
  Gateway call IDs were distinct. The expected revision and initial
  reservation matched. Only the model, messages, response format and
  answer cap survived in the model body.
* The additional 45 model-name bytes raised the initial reservation by
  23 tokens per north request and 22 per south request due to rounding.
  The six prepared pages totaled 61,667 tokens per caller before usage
  corrections. All six crop totals and the separate original-page fixture
  matched `docs/comptech/plan-document-reader.md` at Gateway `de75435d9a`.
  With a fresh minute per page the example limiter stopped every crop
  sequence on call four. A caller should check the whole page's budget
  before starting.
* The separate original-page control matched Gateway's pinned test request
  after replacing its model and both trace IDs. Restoring either short
  example ID failed the body check (400). The missing absolute deadline
  separately failed the header check (400). At that revision Reader's loopback client also
  lacks the signed access and verified receipt headers for this route.

The two projects' scripted evidence agreed and passed Reader's line and
word geometry checks. A fresh export of the saved printed-base run
matched the archived replay. The probe placed that answer in a test
completion envelope under its own model label. The Gateway envelope checker preserved its text and usage when
checking that same label and refused it under the synthetic name. Reader
could not parse the content as a JSON object. Wrapping text cannot supply
positioned words, confidence scores or an echoed copy version. Keep the
[release checks](../docs/MODEL-OPERATIONS.md) in force.

## Reproduce

Use the [drill environment](reader-gateway.md#reproduce) and the sibling
Git clones. Only the pinned commits are exported to a temporary directory.
The first run uses an invented reply. For the second use the private
singleton export from `eval/reader_fixture.py`. No listener, model,
credentials, external service or GPU is required.

```sh
"$py" -IB eval/reader_body_probe.py
"$py" -IB eval/reader_body_probe.py --ocr-replay "$work/replay.json"
"$py" -B -m unittest discover -s eval -p test_reader_body_probe.py
```

## Signed synthetic follow-up

Reader `6471416ae4fb9a033a67359c4661687c2c1f12f3` added a separate signed
trial. We replayed its 12 checks on both Gateway `de75435d9a` and
`b4fc4563b12417a0f1df924b0258ebd1a78219e0`. Both passed with zero
off-loopback attempts. The Reader harness verifies the Gateway Python
export, uses short-lived synthetic credentials, pins two TLS connections,
and observes per-issuer accounting in memory. It bypasses normal startup,
durable storage and external ingress.

* With five available calls both issuers completed 28 crops each.
  The 56 receipts covered 56 lines and 220 scripted word positions.
  The labels, fixed scores and 12-token usage came from a stand-in.
  Neither OCR checkpoint supplied any of this evidence.
* A three-call allowance blocked every page locally before dispatch.
  When the remaining server allowance ran out during a page the fourth
  request failed without partial page text. Cancellation during the
  fourth model call retained its 4,659-token reservation plus the 36
  confirmed tokens on the previous three calls.
* On an unreachable model before dispatch, both revisions gave 502
  and zero daily usage. The newer route also returned the 4,912-token
  minute allowance. The earlier route kept it.

To repeat with the disposable Python environment above, include
httpx 0.28.1 and Starlette 1.3.1. Export only committed Reader files
into a fresh private directory. `py` and the two repository paths should
be absolute.

```sh
umask 077
trial=$(mktemp -d)
git -C "$READER_REPO" --no-replace-objects archive \
  6471416ae4fb9a033a67359c4661687c2c1f12f3 reader bench tests/fixtures |
  tar -xf - -C "$trial"
(cd "$trial" && "$py" -B -m bench.bridge.drill "$GATEWAY_REPO")
(cd "$trial" && "$py" -B -m bench.bridge.drill "$GATEWAY_REPO" --baseline)
```

### Native response fields

We separately replayed 11 invented records in memory through
`ReaderBackend.ready` with a mock transport and `_completion` from
Gateway `b4fc4563b1`. The minimal model list, minimal completion and
completion with documented optional nulls passed. Eight controls failed.

| Location | Rejected change in isolation |
| --- | --- |
| Single model entry | Any one of `created`, `owned_by` or null `parent` added to `object` and `id` |
| Completion | Additional null `prompt_logprobs` |
| Choice | Additional null `token_ids` |
| Message | Additional null `annotations` |
| Usage | Additional null `prompt_tokens_details`, or a total unequal to input plus completion |

The successful optional-null control combined `system_fingerprint`,
`service_tier`, choice `logprobs`, `stop_reason` and message
`reasoning_content`. This describes a pinned parser. It cannot
establish what an actual serving image emits. Gateway's local review
also flagged its step 6 vLLM image. For a future approved trial retain
the native model-list, completion and usage field names, types, nesting
and nullability. Omit credentials, identifiers, prompt text, pixels and
output content from the field inventory. Keep the original release and
routes until both envelope and content checks pass.

### Separate native and Reader checks

A replay at Reader `ba55006` again passed all 12 signed checks with
each of the pinned Gateway revisions `de75435d9a` and `b4fc4563b1`.
It attempted no off-loopback connections. All eight Reader code-area
tests passed in its image-enabled benchmark environment. These checks
still use the scripted identity and evidence.

The [response inventory and in-memory replay](../docs/READER-NATIVE-SHAPES.md)
added 11 model-list and 35 chat cases against Gateway `fd8ddc6abb`
on its Reader branch. The relevant production Python was unchanged
from `b4fc4563b1`. One native completion grew past 256 KiB during
rebuilding. Nine others reached Reader and failed evidence validation.
Reader retained their 423 synthetic tokens. Both the response envelope
and the inner evidence need independent checks.

The inventory accepts model-list, chat or usage objects and emits
counts by approved paths, types, nullability and missing fields.
Unknown keys contribute anonymous counts only. Use it locally on an
approved build before considering a service trial. It cannot attest
to a serving identity, approve a licence, certify usage or prove
geometric correctness.
