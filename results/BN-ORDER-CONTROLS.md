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

## Results

**Restoring the batch order reproduced all 499 archived readings** at
488 edits and 311 exact lines. Every recorded output, count, cap, prompt
length and padded batch width agreed. Reading the direct scan pixels
instead, without changing the batch layout, changed 24 raw readings.
Ten improved and ten worsened. The total rose two edits to 490, while
exact lines rose two to 313. The paired interval for the GER change was
−0.017 to +0.072 percentage points. The earlier five-edit difference
cannot be attributed solely to the JPEG encoding.

| Change | Raw changes | Different padded widths, per row | GER edits before → after | Better / worse |
| --- | ---: | ---: | ---: | ---: |
| Hash order → original order, JPEG | 13 | 481 | 487 → 488 | 6 / 7 |
| Hash order → original order, direct scan | 16 | 486 | 492 → 490 | 7 / 5 |
| JPEG → direct scan, original order | 24 | 0 | 488 → 490 | 10 / 10 |

On 154 matched crops, the single-image comparison reduced the apparent
cost of adding margins from 39 to **15 extra edits**. Six improved, 15
worsened and 133 tied. The descriptive interval now includes zero.
The point estimate still gives no reason to add these margins. The
changed effect mainly came from worse readings on original v5 crops
at batch one. All 169 pairs enter the raw-change counts. Only the 154
with a reference enter edit totals.

| Comparison | Raw changes / 169 | Edits / 3,450 | Paired 95% interval in GER points |
| --- | ---: | ---: | ---: |
| v5 → context, batch eight | 34 | 145 → 184 | +0.557 to +2.307 |
| v5 → context, batch one | 33 | 165 → 180 | −0.275 to +1.941 |
| Batch eight → one, v5 | 6 | 145 → 165 | +0.111 to +0.824 |
| Batch eight → one, context | 5 | 184 → 180 | −0.206 to 0.000 |

Among 151 retained matches the singleton change was 162 → 175 edits.
The three lost positions rose from three to five edits when still read
against their v5 anchors. Counting their 77 graphemes as missing instead
made the total increase **87 edits**, or +2.522 points (+0.899 to +6.634).
Extending crops changed prompt length for 94 of 169 singleton pairs.
Neighboring inputs alone cannot account for the observed errors.

There were no caps or empty responses. The two 499-image runs took
31.27 and 30.92 seconds. The 338 singletons took 71.28 seconds. Peak
allocated / reserved MiB were 2,500 / 4,274 for batch eight and
1,912 / 2,516 for singletons. The inputs differ in size and composition.

| Evidence | SHA-256 |
| --- | --- |
| JPEG replay predictions | `df28865ae04534747b1b2b4ee6b24cc5ebc34a3c8a10ac0c1ae86ddf24fc8fc7` |
| Direct scan predictions | `f5aa3421c7b915381546183aa62fe8bbb9a33d8b6722e5da22c5c9fc18932a75` |
| Singleton predictions | `78df23d82ebeee1bcfe380381d2d05540d3dd1398f94ef7217319468bae4b1e5` |
| Scored controls | `e215b6cd97ec998d695991ca78c3a68a7530e1941225c226bca68e1c6296cbf3` |
