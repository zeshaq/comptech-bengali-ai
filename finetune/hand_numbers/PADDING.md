# Padding and handwriting size on frozen number fields

This is a **post hoc development diagnostic**. The [original gate
study](../../results/HAND-ROUTING.md) identified false readings on
unmarked paper for seed 1218 and low accuracy on small handwriting.
Use only its [3,444 matched fields](../../results/HAND-ROUTE-PROTOCOL.md)
from 41 development sheets. Reuse the three varied readers and the
nine classifiers with their original seeds. No training, editing of
transcripts, choice of threshold or independent validation is involved.

## Frozen factors

| Mode | Geometry | Pixels outside the resized source |
| --- | --- | --- |
| `full_white` | Original centered whole image | 255 |
| `full_border` | Original centered whole image | Border median |
| `ink_white` | Center on detected foreground when safe | 255 |
| `ink_border` | Center on detected foreground when safe | Border median |

The old loader checks every blind ID and source byte. Reproduce its
48 × 288 grayscale array exactly. Border color is the nearest integer
median on the one-pixel source perimeter, counting corners once. Use
the differences of opposite edge medians to estimate horizontal and
vertical linear trends. Subtract those trends for detection only and
center residuals on their perimeter median. The noise estimate is
1.4826 times the median absolute residual on that perimeter.

Both polarities count. A pixel qualifies at absolute deviation at
least the larger of 6 and five times noise rounded up. A zoom needs
three such pixels in some 2 × 2 cell. Use the bounding rectangle of
**every** qualifying pixel, including isolated marks. Fit that
rectangle proportionally within 264 × 32, rounding the scaled full
dimensions down to avoid exceeding the limits. Floor the centering
offsets. Resize the original paper once with Pillow LANCZOS and
paste the whole result. Paper may extend beyond the canvas. Do not
threshold, mask, lighten, copy individual strokes or join components.

Fall back to the original full geometry with the same padding policy
on no signal, any detected foreground at a source edge, invalid resize
dimensions, an unsafe projection or a recoverable zoom resize error.
Keep all such cases in every denominator. Count the reason, source
edge contacts, projected cropping and partial-pixel losses. Any
discarded detected pixel invalidates the study. Report potentially
discarded weaker pixels at the larger of 3 and three times noise rounded
up. These include texture. Neither mask guarantees detection of real ink.
A fit can magnify a control or shrink a tall stroke. A full-image
failure or a missing record stops the run.

## Measurements fixed before reading

* The two primary descriptive contrasts use raw CTC with no gate.
  Compare `full_border` minus `full_white` in nonempty answers on
  246 blank controls at seed 1218. Compare `ink_white` minus
  `full_white` in exact answers on 574 small positive crops across
  three seeds (1,722 readings).
* Repeat both simple effects at the other factor level, the combined
  change against original, and the interaction (effect of border at ink
  scale minus effect of border at full scale). Include all seeds.
  Count gains and losses for each paired event even if both answers
  were delivered. A false delivery gained is adverse.
* Apply the [original policy](ROUTING.md) to each mode. Count raw
  nonempty outputs and all three gates at 0.50, 0.90 and 0.99. Keep
  blank, mixed and every other control, gate passes, coverage, wrong
  positives, exact among returned, referrals, high-CTC errors and
  complete six-crop groups. Include per-seed and view summaries.
  Count a withheld positive as a miss. A changed number can be wrong
  even if the gate passes in both modes.
* Resample whole sheets jointly over both factors, all three seeds,
  groups and views using 10,000 common draws with seed 1217, sorted
  sheets and nearest-rank central 95% bounds. Count undefined draws.
  Report percentage points. These intervals condition on the fits
  and on the same reused synthetic panel. No claims about deployment,
  natural fields, new writers, calibration or automatic acceptance.

Require the original 9 output files to match **byte for byte**,
including every ID, CTC float and gate float. Require identical reader
output across the three gates at each seed/mode, common geometry and
fitted array digests across seeds, frozen locks and verified transfers.
A missing or mismatched control, duplicate or reordered row, changed
code, crop loss of detected foreground or invalid score blocks the
comparison. Timings are diagnostic. Report CPU preparation separately
from each combined reader and three-gate loop.

## Private replay

Use the same isolated software, Pillow 11.0.0 and L40S as the original
gate study. Include the original `route_read.py`, `route_fit.py`,
`read_hand.py`, `fit_hand.py` and `hand_ctc.py` beside the new script.
Mount the original blind inputs, both locks, the matching varied reader
and three classifier folders read-only. Keep references local. Start a
fresh process per seed in order 1217, 1218, 1219. Each pass uses FP32,
TF32 disabled, the unchanged order and batches of 128. The white
warmup is separate. Write into a new owner-only output.

```sh
python -B /code/field_padding.py --seed "$SEED" --input /input \
  --reader-lock /reader.lock --reader /reader --lock /router.lock \
  --pin c655038109630b687a92983c0d4f1cc6543838fd55a804cd73c84b402bb7a78d \
  --routers /routers --out /out/run
```

The classifier folders are `/routers/{distinct,repeat,intruder}-SEED`.
Transfer into `$LAB/hand55/reads/$SEED`. In that folder run the following
with Bash and put its output alongside the folder as `$SEED.hashes`.

```bash
sha256sum summary.json geometry.jsonl \
  {full_white,full_border,ink_white,ink_border}-{distinct,repeat,intruder}.jsonl
```

Run `python3 -B eval/field_padding_study.py "$LAB"` on the workstation.
Keep all images, traces, per-field geometry, IDs and scores private.
Use the BPS2025 v3 attribution and derivative notice in the linked
panel protocol for these resized copies.
