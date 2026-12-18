# Every eight-line receipt fit the development budget

**Reader preflight passed 96 of 96 pages for each caller under the
ten-call development limit. The three-call sample passed none.**
Every page needed eight requests. The largest page reserved 45,484
tokens, leaving 34,516 in an empty 80,000-token minute. The call
limit alone prevents the sample configuration from handling these
pages. Preflight the entire page before sending a first crop.

A separate in-memory response replay preserved all 768 positioned
lines and both sets of review results per caller. Only 58 of the
96 original transcriptions were completely correct. All recognition
errors survived the round trip too.

## What this tested

We used the [96 invented bilingual receipts](READER-RECEIPT-PAGES.md)
and [archived scratch OCR observations](READER-FIELDS92.md).
They form 48 related pairs. The same 432 distinct crop PNGs supplied
768 occurrences at the correct rotations. Each caller saw the same
pages once. The two issuers and the two amount-check settings do not
increase the size of the evaluation set.

The [frozen comparison](../eval/READER-BUDGET103.md) used Reader
`704f61294ba2170a9d6bcdff672d9d7be24a6640` and Gateway
`fd8ddc6abbec4001f688538f909dbd7ce48a84eb`. The current Reader
recreated each prepared image, band and crop from the archived page.
We called its part builder and budget check directly on these
verified crops. We used a temporary in-memory fixture object for
each PNG, rotation, line index and issuer in Gateway's parser.
We left the public trial's separate approved roster unchanged.

No service ran. The experiment made no network calls and measured
no actual token use, authentication, quota persistence or model
latency. The [signed test](READER-BODY-PROBE.md) covers a different
question. Neither check grants an application access to a model.

## Request sizing

For each crop, Reader reserves half the original request bytes rounded
up, plus an allowance of 2,048 answer tokens. We checked this against
Gateway request preparation before comparing page totals. The model
body had the expected image, instruction, model, response format and
answer cap. The preparation step kept the caller metadata, request
identifiers, revision and reservation in the attempt record. Across
both callers 1,536 Gateway identifiers were distinct. The opposite
caller failed all 1,536 body checks with 403. Substituting a whole-copy
grant alone failed all 1,536 with 400.

| Quantity per crop | Minimum | Median | p95 | Maximum | Total per caller |
| --- | ---: | ---: | ---: | ---: | ---: |
| PNG bytes | 2,480 | 3,780 | 5,212 | 5,852 | 2,975,367 |
| digidoc request bytes | 4,397 | 6,142 | 8,053 | 8,903 | 4,811,060 |
| DataMesh request bytes | 4,398 | 6,143 | 8,054 | 8,904 | 4,811,828 |
| Reserved tokens | 4,247 | 5,119.5 | 6,075 | 6,500 | 3,978,778 |

The DataMesh identity made each body one byte longer. Each digidoc
request had odd length and each DataMesh request had even length.
Rounding therefore produced the same reservation on every crop.
Rounding once after concatenating all eight bodies would undercount
digidoc by four tokens per page, 384 over the run.

| Reserved tokens per page | Pages | Minimum | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 96 | 39,042 | 41,345 | 43,924 | 45,484 |
| 0° | 24 | 39,218 | 40,941 | 44,512 | 44,606 |
| 90° | 24 | 39,042 | 41,495 | 43,664 | 43,776 |
| 180° | 24 | 40,132 | 41,711 | 45,480 | 45,484 |
| 270° | 24 | 39,246 | 41,129 | 43,668 | 43,838 |
| Sans regular | 24 | 39,042 | 39,648 | 41,060 | 41,122 |
| Sans bold | 24 | 39,486 | 40,275 | 41,692 | 41,730 |
| Serif regular | 24 | 40,742 | 41,917 | 43,272 | 43,278 |
| Serif bold | 24 | 42,742 | 43,524 | 45,480 | 45,484 |

The two breakdowns overlap. Content also varies between pages.
Percentiles use nearest rank. Each preflight started with empty
windows for requests, 80,000 minute tokens and 240,000 daily tokens.
For each page we separately checked the exact call and token limits,
then one less call and one less token in each window. All 768
boundary checks matched. The totals are independent reservations
before any usage correction. Two such pages would require 16
requests if they shared a single ten-call allowance.

## Response evidence

We replayed all attempted replies independently of budget decisions.
The [adapter](../eval/reader_line_content.py) used measured extents,
word positions, OCR text and calibrated line and word scores. It
joined words into a line and derived the script labels. The test
supplied the synthetic model identity, version echo, envelope and
usage. Gateway checked the completion and rebuilt the response.
Reader checked headers, usage, strict content and original geometry.
The cumulative budget covers the rebuilt response bodies for one page.

| Response bytes per page | Minimum | Median | p95 | Maximum | Total per caller |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inner content | 4,735 | 5,217.5 | 5,475 | 5,507 | 498,735 |
| Simulated upstream envelope | 7,523 | 8,049 | 8,342 | 8,367 | 771,039 |
| Gateway response | 7,867 | 8,393 | 8,686 | 8,711 | 804,063 |

The largest rebuilt page left 253,433 of 262,144 bytes available.
Each side checked the same 768 simulated usage entries per caller,
totaling 96,384 prompt and 11,136 completion tokens. This is a
scripted total of 107,520 per caller. Count each entry once.
It cannot predict a model's usage or justify revising the limit.

Every page matched its original study 92 record in canonical JSON
for both digidoc and DataMesh. The word text, positions, scripts,
scores, extraction and both review modes survived unchanged. The
archive contained 2,980 emitted words, 2,976 matches, four extras
and 2,930 correctly placed exact readings. Of 288 target field
slots, 219 were correctly observed, 29 dates were ambiguous, four
amounts were invalid and 36 were absent. The optional check added
31 issues on correct amounts. Preserve the warning links and
original readings in any future trial.

## Reproduction

Use a private lab copy with the [study 92 artifacts](READER-FIELDS92.md)
and [study 99 drill interpreter](READER-ROLE99.md). Assign DRILL,
L, READER and GATEWAY to the interpreter, lab and two local repository
paths. Use the [replay](../eval/reader_budget103.py) from `a3ca9a5` and
a fresh output filename. Both repositories are read through local
Git objects. The pinned integration tests run when invoked directly in
the isolated interpreter.

```sh
set -eu
umask 077
"$DRILL" -IB eval/test_reader_budget103.py
"$DRILL" -IB eval/reader_budget103.py "$L" "$READER" "$GATEWAY" "$L/scores/budget103.json"
```

Two runs used fresh identifiers and produced byte-identical aggregate
JSON. Independent calculations predicted the ordered request lengths, reservations,
content sizes, upstream sizes and rebuilt lengths for every page
and crop. The [tests](../eval/test_reader_budget103.py) also cover
late rejection, a bad usage total, changed image binding and cumulative
size failure with no retained partial text.

| Evidence | SHA-256 |
| --- | --- |
| Aggregate on both runs | `1c9a290a0dbbada0c40da08917d9905f8acf2a666b6815ff0b6d8af8d726a467` |
| Independent request check | `8c1912aeab1bc44385afed6de7ef224bfef8dc60ab3b1086365084a473189371` |
| Independent rounding check | `6a5e1fda2ced87b70d28123cb9cec1004383a293916082ae9a38d3fc59c96eb8` |
| Independent response check | `9cd15f0ac14131f34f2f1cf79165e96824e0ad5da67d31aed50ecd54d06d1057` |
| Ordered reservations for either caller | `4e0ae42be89eebde186fbed87835431128db7a45b5029f3bdaf763a63c582d01` |
| Ordered rebuilt sizes for either caller | `52b0f9f3a904e1cb07295d7019923cf263cf45b21505fb7e26b69f9bd4b8b6d3` |
