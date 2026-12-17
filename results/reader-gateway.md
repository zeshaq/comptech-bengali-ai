# Document Reader and AI Gateway compatibility · 17 December 2026

For the later opt-in synthetic parser at `de75435d9a`, see the
[request compatibility check](READER-BODY-PROBE.md). The results below
refer to the original text-only configuration.

**Keep the existing routes.** The native Reader request still fails at AI
Gateway. The offline replay verified the two application identities and
accounting. It involved no deployment, real issuer, live model service or
network connection. These observations apply to the Comptech data-plane
profile. Gateway revision `ae5bda992c` records that CD and DevSecOps retain
a separate full image. Verify the target image and its policy before relying
on these checks in a cluster.

The [drill](../eval/reader_gateway.py) reads immutable Git exports from
Document Reader `f3cbe4e89ec487f38dee2d31a015659ff6f024df` and Comptech AI
Gateway `bd35eb84c69b039ba2fbb5fe69aa137e2494ab11`. It uses Reader's
`tests/fixtures/request.json`, invented independently of the Reader holdouts.
The decoded PNG SHA-256 is
`456de1b93f162084838953e4524d6fcf924a31630078d75bb763eb9465aee5c7`.

## What ran

Reader's `engine.payload` built the native body. Requests went through
Gateway's ASGI `RequestFilter`, `SignIn`, `ModelRules`, `Limiter`,
`AnswerGuard` and `Ledger`. The sample Reader sign-in rules used temporary
ES256 keys with local public key files. Separate in-memory keepers received
the records. The drill set the filter ready directly and substituted a
replay engine with a usage report for LiteLLM and the model server. It did
not run the production startup checks or Reader's HTTP server.

| Check | Observed result |
| --- | --- |
| Unsigned native request, bad signature or expired token | 401 |
| Unregistered application or unapproved model | 403 |
| Signed native body | 400 |
| Metadata alone or inline PNG alone on an otherwise allowed request | 400 for each |
| Changed caller, call ID, remote image or substituted content | Refused locally before replay |
| Token limit and fourth request in one minute | 429 for each. The other application retained its own quota |
| First platform's unavailable keeper and retry | 503 both times, zero backend calls. Recovery reopened its gate |
| Other platform's simulated engine outage during that failure | 503 from engine became 502 at Gateway. No raw error or fallback |
| Two concurrent scripted calls | Both passed Reader's position and confidence checks |
| Printed OCR replay | Gateway answered. Reader rejected the response |
| Return to the scripted control | Position and confidence checks passed again |

The successful transport control sent **only a text lookup for this fixture's
digest** to the approved `local-model` alias. No image or metadata travelled
in a text field. The replay backend had the answer in memory. It received
no authorization header. The drill enforced six distinct admitted calls,
each with paired write-ahead and final records. It checked the remaining
per-application minute budgets, including the estimate retained for the failed
call. It found no token, prompt, image or answer markers in records or captured
logs. The Python socket audit hook reported zero connection attempts.

The drill joined each Reader call and correlation ID to the Gateway tuple
`(start_up_id, platform, call)` through request-local memory. It checked
digidoc north AIX-020 and DataMesh south AIX-021 separately. This link
exists only in the drill. A completion ID cannot identify a gateway record.
A live client needs Gateway to expose a call ID bound to the record and the
actual served revision. The real Reader client also needs service sign-in.

## Printed model result

A separate offline L40S run of the [OCR benchmark](../docs/OCR-BENCH.md)
at `5ea307457ce9f1759e3238ab261bd5ff54892015` used
`hasanmdsadadul/PaddleOCR-VL-1.6-Bangla` at
`1429249a4aff1455812af052e58701cf2462684c`. With RGB, `OCR:`, BF16, greedy
decoding, a 256-token cap and batch size one, the model used 166 input and
3 output tokens including EOS. Generation took 36.90 ms after one warmup.
Peak PyTorch allocation was 1,762 MiB. This one example supplies no latency
distribution or accuracy estimate.

The exported replay matched an independent untrimmed run on image, model,
revision, text and both token counts. Reader's `engine.result` accepts only
`scripted-ocr` at `fake-1`. Independently, the real text did not parse as a
page object. Never represent plain OCR as positioned words or fabricate
scores. Reader owns line preparation, geometry and evidence validation.

Both [OCR checkpoints](../docs/OCR-BENCH.md) carry CC BY-SA 4.0. Gateway's
`docs/comptech/feature-licences.md` and `model-server/fetch_weights.py` at the
revision above limit model weights to Apache 2.0 or MIT. Its actual lock
checker accepted the bundled lock and refused a copy with only the licence
changed to `cc-by-sa-4.0`. Keep both OCR checkpoints outside the live stack
under this policy. Neither a private host nor an upstream Apache notice
changes the gateway's model approval.

## Line request budgets

Reader `95ab266cddf4993e5901908e07efc4d68795dae4` added the scripted
`printed-lines` operation. The [preflight](../eval/reader_preflight.py)
recreated all six frozen `synthetic-line-pages-1` layouts and 28 crops,
with the exact prepared pixels, inline base64 and JSON serialization.
It used the `scripted-ocr` placeholder, 32-character call, correlation
and crop nonce values, and Gateway's `limits.estimate`. No requests were
sent. Both example applications have independent limits of 3 requests per
minute, 80,000 tokens per minute and 240,000 per day. These are proposed
test values. There is no active Reader grant in this experiment.

**A fresh three-request window would stop every line-based page at crop
four.** The pages need four or five calls each. One page fits the example
token budget before any usage reports. Across all six pages the sum of the
initial reservations for crops exceeds one minute's allowance. Reservations
are half the full JSON bytes rounded up, plus 2,048 answer tokens per call.
Later usage reports can change these charges.

| Example application | Input | JSON bytes per call | Reserved per call | Reserved per page | All six pages |
| --- | --- | ---: | ---: | ---: | ---: |
| digidoc north AIX-020 | Prepared page | 12,910–20,446 | 8,503–12,271 | 8,503–12,271 | 61,529 |
| digidoc north AIX-020 | Ordered crops | 3,344–6,024 | 3,720–5,060 | 16,782–22,974 | 121,754 |
| DataMesh south AIX-021 | Prepared page | 12,911–20,447 | 8,504–12,272 | 8,504–12,272 | 61,535 |
| DataMesh south AIX-021 | Ordered crops | 3,345–6,025 | 3,721–5,061 | 16,786–22,979 | 121,782 |

An independent capture of Reader's `read_lines` with a scripted in-memory
responder gave the same 28 request sizes and total reservations per caller.
Gateway still rejects these image bodies before token admission. If an
approved protocol becomes available, budget all crops before starting a page.
Measure the real template and credential path under the agreed deadline.

The separate offline `OCR:` trials at `5ea3074` used a 256-token cap.
The archived prediction hashes match Reader's `bench/line_pages/README.md`
and all 68 image hashes matched the reconstructed inputs. Their shorter
prompt and text-only answers cannot predict structured Gateway usage.

| Model and arm | Input tokens | Output tokens including EOS | Total | Tokens per page |
| --- | ---: | ---: | ---: | ---: |
| Printed base, six pages | 1,268 | 84 | 1,352 | 171–324 |
| Printed base, 28 crops | 5,046 | 284 | 5,330 | 758–986 |
| Handwriting v1, six pages | 1,268 | 49 | 1,317 | 171–314 |
| Handwriting v1, 28 crops | 5,046 | 288 | 5,334 | 758–986 |

## Reproduce

Use Python 3.12 and local clones with the commits above. Supply `--reader`
and `--gateway` to override the defaults under the home directory. The
first run substitutes synthetic plain text for the candidate and needs no GPU.

```bash
umask 077
work=$(mktemp -d)
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install --only-binary=:all: PyJWT==2.15.0 cryptography==50.0.0 \
  fastapi==0.136.3 starlette==1.3.1 httpx==0.28.1 PyYAML==6.0.3
"$py" -B -m unittest discover -s eval -p test_reader_fixture.py
"$py" -I -B eval/reader_gateway.py
"$py" -B eval/reader_preflight.py
"$py" -B eval/reader_fixture.py prepare "$work/input"
```

To verify the offline token totals, append the two archived Reader
`predictions.jsonl` paths to the preflight command. It accepts only the
two exact files recorded by Reader. No predictions are needed for the
example reservation estimates.

For the measured case, use the private `input` directory above as `INPUT`
in the [lab instructions](../docs/OCR-BENCH.md#reproduction-on-the-lab-host).
Use the script from `5ea3074`, printed base, batch size one and a fresh output
directory. Set `run` below to the local copy of the completed `out/run`
directory. All inputs, model output and replay files stay outside Git.

```bash
"$py" -B eval/reader_fixture.py export "$run" "$work/replay.json"
"$py" -I -B eval/reader_gateway.py --ocr-replay "$work/replay.json"
```

The [exporter](../eval/reader_fixture.py) checks the singleton input, script,
revision, generation settings, completion and token counts. It rejects adapter
metadata and unreviewed options. The drill bounds the entire ASGI exercise
to ten seconds, including the wait for both concurrent requests. The single
padded input width equals the prompt token count for this run. Add
`--compare "$independent"` to check the complete replay against a separate
raw capture. The older `f8c3cd8` runner trims decoded text, so its export
requires this comparison and refuses any difference.

For a future approved trial, follow Reader's `docs/gateway-development.md`.
Test bounded inline PNGs, verified feature identities, trace propagation,
quota effects of image size, gateway-only network access, failures and
rollback against a permitted private vision model. Keep hosted grants off.
