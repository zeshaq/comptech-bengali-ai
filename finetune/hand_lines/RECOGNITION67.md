# What does automatic cropping cost on handwritten pages?

Fix this diagnostic after the [input](PAGE67.md) and [detector](LAYOUT67.md)
checks and before running a recognizer. The same eight training folders
have already been examined at line level. Our question concerns the
difference between two methods of obtaining crops from the same scans.
This study cannot establish independent handwriting quality.

## Fixed comparison

The primary endpoint is **v5 minus direct grapheme error in percentage
points** on the 31 fully labeled pages, using the three Both fits from
[61](WRITER-VARIATION.md) with the [16-prefix ensemble and training
prior](DECODE.md). Pool the edits and reference graphemes. For paired
95% limits resample all eight folder groups with replacement, counting
all 8⁸ ordered draws with their exact multiplicities as in
[line_pilot](../../eval/line_pilot.py). A positive difference means
more errors. Report a clear additional cost only if the lower limit
is positive. Keep page and line endpoints separate.

Join raw lines in detector order with one ASCII space between adjacent
entries. Use the supplied ordinal order for references. Keep empty
entries, additional detections and order errors. Apply the pilot
normalization once to each joined string. Also count word edits, exact
pages, literal and NFC text, and ordered raw decimal digits with and
without script identity. Keep zeroes and count invented digits on
digit-free references. Do not patch punctuation, numbers, names or
word boundaries.

Compare v3 and the Original fits as secondary checks. Compare direct
grayscale inputs with the earlier JPEG observations for the **same**
61 checkpoints. This contrast also includes changes of bucket, batch
composition and order. It does not isolate a compression effect.
Retain the three individual greedy paths, ensemble greedy, ensemble
beam and ensemble beam with the fixed prior for each condition. Save
all twelve CTC paths including individual beam controls. No winner
selection or adjustment after seeing results.

## Location and line checks

Match each route independently to all 706 rectangles by effective
unclipped crop footprints. Use [convex IoU](../../eval/spotting.py)
at least 0.50, [maximum cardinality](../../eval/grid_recognition.py),
then maximum summed IoU and earliest indices. Text is unavailable to the
matcher. Count misses, extras and order inversions. The four trailing
rectangles lacking transcripts participate in geometry only. Score all
702 labeled lines and separately the 564 with less wording overlap.
Charge a miss or unsupported crop as empty with no exact credit. Count
extras in the joined result on fully labeled pages. Report digit value
and script errors and conjunct retention alongside grapheme edits.

## Observation order and integrity

Run Original then Both for seeds 1217 and 1218, then Both and Original
for 1219. Use one isolated process per state, the same single L40S,
runtime, preprocessing, FP32 inference and batch 32 as study 61. Keep
tails, margins and all frames. One warm batch per nonempty width.
The 1,499 distinct digest-ordered padded crops occupy 562, 849, 82, 5
and 1 rows of increasing width. All 2,155 occurrences fit. Only these
anonymous arrays, their file checksums and the reviewed inference code
go to the isolated lab with the already resident states. No page files,
source names, labels, vocabulary, route membership or scores go with
them. Retain the [BN-HTRd attribution and derivatives record](PAGE67.md)
with the private outputs.

Check the six sets of FP32 emissions against every recorded greedy
frame and the logical ID conversion before freezing them together.
Run the original Python decoder on CPU. Extend its input shape check
only for the six longer crops (320 and 384 frames), using identical
log-softmax, mixtures and prefix search. Cross-check with separate
native code where supported. Seal decoded IDs before opening local
references. Any mismatch in shared paths blocks reporting. No fine-tuning,
held-out partition, service, external provider or release change.

| Input | SHA-256 |
| --- | --- |
| 61 locked fits | `6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d` |
| 61 original emissions | `bf6ad38f1c6b374708f3043c2c023ec0087074baeff59597d87a92e5221fc1ab` |
| 61 scored replay | `525a156b1153102bd98ac56b905feaeafa47314788ed960cb065d977ac634b5c` |
| 67 linked scans | `13be44c31a98c1f05114663ad0de60ac49f73d2182f76a8327e269364d9276e9` |
| 67 ordered routes | `c98d1d74e0fbcf12416ea0f637c00ccf8f37c58b3b566a8da58ef91740bdd185` |
| Blind checksum file | `029f6363c6e2982943ac67d9d581fa8a2a104d3d1f527c90849dbbf7f70919c6` |
