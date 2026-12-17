# Reader model response inventory

**Nine invented replies passed Gateway's model envelope checks, then
failed Reader's evidence checks.** The nine Reader receipts still carried
all 423 synthetic tokens. Check both outcomes before claiming a model
supports positioned reading.

The [offline tool](../eval/reader_native_shapes.py) separates a reusable,
content-free field inventory from a replay of fixed synthetic cases.
It supports the [model handoff](MODEL-OPERATIONS.md) and complements the
[signed synthetic drill](../results/READER-BODY-PROBE.md).

## Inventory a local response body

The inventory uses only the Python standard library. The CLI reads one
UTF-8 JSON object from standard input. These examples use invented data.

```sh
printf '%s' '{"object":"list","data":[]}' | python3 -ISB eval/reader_native_shapes.py inventory models
printf '%s' '{"choices":[],"usage":null}' | python3 -ISB eval/reader_native_shapes.py inventory chat
printf '%s' '{"prompt_tokens":0}' | python3 -ISB eval/reader_native_shapes.py inventory usage
```

For multiple observations, call `inventory(kind, samples)` with one bytes
object or a list or tuple of bytes objects. Keep model lists, chat
completions and standalone usage objects separate. Chat inventory already
includes nested usage. Preserve counts by server build and operation.

* Each reviewed field path records observations by JSON type.
  `present` includes explicit nulls. `absent` counts missing keys only
  when their parent object was observed. The `[]` paths pool array
  elements. Omitted counters are zero. Observed nulls describe those
  samples alone.
* Output paths come from a fixed vocabulary. `unknown` counts extra keys
  by reviewed parent. Opaque leaves, including assistant content, errors,
  tool payloads and unrecognized subtrees, supply no child paths.
  No identifiers, values, dynamic names, raw hashes or exception details
  enter the inventory.
* A non-object, invalid UTF-8, duplicate key, unpaired surrogate, nonfinite
  number, more than 32 nested containers or more than 256 KiB increments
  `invalid` without contributing field counts. The CLI exits 2 for invalid
  input. An empty object can be inventoried. Shape alone proves neither
  protocol compliance nor correct usage accounting.

## Replay the pinned parsers

Use local Git clones and the [offline drill environment](../results/reader-gateway.md#reproduce).
The check used Python 3.12.3, httpx 0.28.1, httpcore 1.0.9, Starlette
1.3.1 and cryptography 50.0.0.

```sh
"$py" -IB eval/reader_native_shapes.py replay "$READER_REPO" "$GATEWAY_REPO"
"$py" -B -m unittest discover -s eval -p test_reader_native_shapes.py
```

Only pinned Python sources are exported to a temporary directory. The
replay uses an in-memory response for Gateway's readiness check, then
its JSON decoder, completion checker and response serializer. The lab
checks the native and rebuilt byte caps separately. It supplies
synthetic crop dimensions, page geometry and receipt context to Reader's
`bench.bridge.contract.reading`. Successful readings must preserve the
scripted text, scores and bounds after a top offset and quarter turn.

| Source or result | Pin |
| --- | --- |
| Reader | `ba5500638abb6cb39a911f73902c90c5e0455cd6` |
| Gateway | `fd8ddc6abbec4001f688538f909dbd7ce48a84eb` |
| Replay stdout SHA-256 including final LF | `d5c3839734de7b67428a3fcafdd8d5a5cf7cae70eb480fead335d5ee3921d49c` |

Only the minimal matching single entry passed readiness among 11 model
lists. Extra fields failed even when null. Of 35 chat cases, 13 passed
the native envelope check. The table accounts for all 35.

| Final stage | Cases | Synthetic usage reaching Reader |
| --- | ---: | ---: |
| Native rejection | 22 | No receipt |
| Exceeded rebuilt size | 1 | No receipt |
| Reader rejected content | 9 | 306 input + 117 output |
| Reader accepted evidence | 3 | 58 input + 16 output |

One native reply occupied exactly 256 KiB. Rebuilding it with Gateway's
own completion identifier and timestamp exceeded the cap. Its 37 native
tokens remain separate from the 497 tokens in the twelve Reader receipts.
The accepted cases included explicit zero usage. That tests the parser
and says nothing about actual model cost or quota charges.

Reader rejected plain text, a duplicate inner key, a wrong crop version,
zero or two lines, no words, failed containment, a lossy score and a
line break. Each retained a distinct usage record. The replay reports
the supplied synthetic counts for each verified envelope and checks
them against the receipt whenever Reader saw it.

All eight [tests](../eval/test_reader_native_shapes.py) passed. Six run
without the sibling repositories or replay dependencies. The two replay
tests use the usual clone names under the home directory. Tests include
private-looking markers in keys, values, malformed input and path errors.

## Limits

The replay uses only built-in invented cases. It made no requests,
accessed no credentials, and exercised no serving image, route, grant,
billing ledger, OCR accuracy or release identity. It establishes no
model eligibility. A future owner-approved trial must inventory actual
native responses before any mapping, verify the exact serving identity
separately and retain independent evidence of recognition quality and
measured usage. Keep the strict Gateway profile unchanged.
