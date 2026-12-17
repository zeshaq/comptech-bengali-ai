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
  separately failed the header check (400). Reader's loopback client also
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
