# Does the handwriting width rule transfer beyond the fitting pages?

The [training replay](../../results/GUARD97.md) recovered 53 of 58
saved edits on pages seen by both detector and text reader. Compare
the **unchanged** rule on the [33 diagnostic scans](../../results/HAND74.md).
The eight original folders were excluded from recognition, detection
and edge training. They have been evaluated before. They are neither
a release set nor evidence of distinct authors. Use the same grayscale
versions of BN-HTRd v4 training material by Md Ataur Rahman et al.
under CC BY 4.0, with [the existing preparation and exclusions](DATA.md).
Keep every image, trained tensor, reference, source link, crop, text
and per-example output in the private lab. No Desktop corpus, new
labels, tuning, GPU, external service, deployment or added training.

## Freeze geometry before reading

Reuse the 705 ordered detector proposals on the verified anonymous
images from study 74. No detector rerun. Reconstruct all original
Base rectangles, pixel and padded image hashes. Require identity by
occurrence with the archived layout. Predict each edge correction
once per proposal from the original grayscale image with the three
[sealed study 79 heads](MARGINS79-RUN.md), one inference batch per
page per head. Preserve the model order, arithmetic mean, caps, rounding,
bounds and degenerate fallback. Ignore Median and never load any of
the training pages. Keep all crop identities and counts, including
extras and repeated shapes. Compare three routes.

* Base always keeps the detector rectangle.
* Learned always uses the corrected rectangle.
* Guard uses the [study 97 choice](GUARD97.md). Use Learned only
  when it is supported and either Base is unsupported or Learned fits
  the same or a smaller padded width. Resolve equal supported widths
  in favor of Learned. If both are unsupported keep Base with no
  reading. Check actual coverage at each width ceiling independently.

Export the union of supported observations in ascending bucket and
raster SHA-256 order. Reuse identical padded raster bytes within
each bucket. Keep every occurrence mapped to a slot. Preserve the
original 48-pixel height, grayscale, LANCZOS and side padding.
Verify all proposals and observations before use. Never expose any
reference or crop provenance to a text model.

## Fresh, matched CPU observation

Use the three study 61 Both final states in order 1217 through 1219.
Use deterministic FP32 CPU, four threads per process, fixed groups
of 32 within each bucket and one final short batch if needed. Keep
the entire sequence including margin frames and retain the unedited
logits, frame paths, hashes and costs per width. Do not change the
model, language prior, length treatment, threshold or decoding rules.
Record the interpreter and libraries. Check repeated readout on an
invented batch before observation. Seal all three outputs before
decoding. Verify the arithmetic mixture and width-16 prefix search
using both the compiled and independent Python implementations,
checking every winning path before accessing the scoring references.
Use the original fitted four-gram for the primary comparison and
the same beam without the prior descriptively. Measure drift against
the archived L40S Base readings separately. Different batches,
hardware and floating point kernels can alter readings. Compare all
three routes within this new CPU run.

## Matched comparison

Primary is Guard minus Base in grapheme error percentage points
on the 31 fully linked pages. Join every emitted line in original
order with spaces and score with study 67. Count extra, missed,
unsupported and empty observations. The two incompletely labeled
pages remain in the geometry and line tables. Use the study 67
polygon assignment at IoU ≥ 0.50 without text, once per route.
Retain all 702 linked lines, including the 564 less familiar lines
as a separate diagnostic. An unmatched reference has empty text.
The four unlinked lines count only in geometry. Report complete
and literal lines, word and code point errors, digit sequences,
values and inventions, conjuncts, assignment changes, original and
padded widths and unsupported cases. Include gains and losses for
each contrast. Also report Learned against Base and Guard against
Learned. Use the exact distribution of all eight-folder ordered
resamples with replacement and the study 67 nearest ranks for
paired 95% intervals. No method selection across secondary results.

Continue to fresh research only if the upper primary limit is below
zero and Guard loses no support at any width ceiling relative to
Base, no net matched boxes, no ordered pages, no normalized exact
pages or lines, no exact digit sequences or digit values on the 702
lines, no correctly read conjuncts, and adds no invented-digit lines.
Require independent verification before interpreting the result.
No automatic deployment, correction, caller decision or production
authorization follows from this diagnostic.
