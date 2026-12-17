# Batch order and crop context on verified development lines

The [previous page study](BN-DEVELOPMENT-LAYOUT.md) re-encoded the original
499 JPEGs as PNGs and changed the order of inference. All 499 RGB arrays
and prompt lengths matched the archived run. Thirteen normalized readings
changed. All thirteen also changed padded width, as did 468 other lines.
The association alone cannot establish a numerical cause.

## Frozen follow-up

Use the same v1 weights and GPU as the two archived runs, with the
[ordinary benchmark](../scripts/bench_ocr.py), greedy BF16, SDPA, dynamic
cache, 256-token limit, seed 42 and the original prompt. Three new runs
use the same 1,698-image development pool. Only the anonymous manifests
change. The scorer verifies their byte-level identity against a local lock.

| Manifest | Rows | Batch | Order and comparison |
| --- | ---: | ---: | --- |
| jpeg | 499 | 8 | Original verified development order. Compare with the archived JPEG run. |
| source | 499 | 8 | Same order and dimensions. Compare against the new JPEG replay. |
| pairs | 338 | 1 | 169 changed detections in ledger order, v5 then context. |

Check every reconstructed JPEG control against the decoded original RGB
pixels. Pair the source by physical ordinal, accounting for the missing
label. The replay requires equality of raw and trimmed text, token counts,
cap indicators, prompt lengths and all 63 batch widths. The benchmark
stores decoded responses and counts. It cannot establish token ID or logit
identity. Report any replay or alignment failure.

For batch one, score the **154 anchored** pairs against their original v5
references. Separate 151 retained matches and three lost matches. Also
report the effect of assigning an empty reading to the three losses in
the geometric comparison. The remaining 15 pairs lack a matched reference
and contribute only observable differences. The `all` section compares 169
readings per side with accuracy denominators restricted to the 154 matched
pairs. Compare both sides separately with their earlier batch-eight union
predictions, including prompt and padded-width changes. Batch one removes
other images from each batch. Context may still change image and prompt
dimensions. The experiment measures the changed detections only.

Use [the earlier normalization, caps and paired intervals](BN-DEVELOPMENT-LAYOUT.md).
Score the two 499-line controls separately from the singleton comparisons.
Repeated development data and four writer folders limit interpretation.
No deployment or new training follows from this diagnostic.

## Offline replay

Use owner-only directories outside Git. For the original stage, verify
the existing lock. To reconstruct it elsewhere, run `stage` with a fresh
destination instead of `verify` and omit the lock argument.

```sh
umask 077
S=scan-service/eval/bn_order.py
PIN=3bc347c7a26b4f347f16c45d2548aeeed02ce35cecf98cce4a1ba03200cb376d
python3 -B "$S" verify "$LAB" "$LAB/bn-order39" --lock-sha "$PIN"
python3 -B -m unittest discover -s scan-service -p test_bn_order.py
```

Follow the [isolated lab procedure](../docs/OCR-BENCH.md). Mount existing
`bn38/inputs` read-only and overlay only the corresponding anonymous
`manifest.jsonl` read-only for each process. Preserve the old manifest.
Keep the local lock, references and ledger on the scoring workstation.

```sh
# Each fresh offline process uses the table's batch size and a new output.
python3 -B scripts/bench_ocr.py --model v1 --lab "$MODEL_LAB" \
  --input "$INPUT" --batch-size "$BATCH" --out "$NEW_RUN"
# After transfer and comparison of file hashes with the trusted host,
# place results under results/bn-order39-{jpeg,source,pairs} in the lab.
python3 -B "$S" score "$LAB" "$LAB/bn-order39" --lock-sha "$PIN"
```

The [scorer](../scan-service/eval/bn_order.py) binds both archives and
validates the observed device, runtime, original inputs and new runs.
Local output digests alone cannot authenticate a remote process.
The source attribution, license and offline-use terms in the
[original protocol](BN-DEVELOPMENT-LAYOUT.md) apply unchanged.
