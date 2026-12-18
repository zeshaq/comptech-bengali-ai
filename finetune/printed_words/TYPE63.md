# Does changing Latin fonts in training help mixed-script codes?

The [development panel](../../results/TYPE63-FIELDS.md) and
[scorer](../../eval/type63_metrics.py) are frozen before fitting. This
is an offline paired study of known one-word rectangles. It estimates
transfer from **one** letter in short training codes to **two or four**
letters in unseen codes of length 11–13. It cannot establish page performance.

## Paired supplement

Draw 12,288 fresh codes of length 7–11 with one mixed-case Latin
letter. Use 32 per cell of digit pattern (ASCII, Bengali, alternating,
block), letter position (first, interior, last), Noto font style
(sans or serif, regular or bold) and size (22, 25, 28, 32, 36, 40, 44,
48). Vary letter, length and orientation within cells. Include exactly
one initial zero in 12 of each 32 when the letter is not first, and
force an adjacent repeated numeric value at two retained positions in
eight other cases per cell. Additional repeats may occur by chance.
Preserve each assignment when redrawing the digits.

Use the eight opaque development inventories and the same historical
guard. Both full and stripped decimal sequences must be in the
training SHA-256 range 0–111. Exclude decimal aliases up to 24 digits,
families, case/script variants, original and normalized images where
available. Only the intended duplicates between arms are allowed.
Use fresh code and drawing seeds independent of earlier experiments.

* **Noto** uses Noto Sans or Serif for the Latin letter and ASCII
  digits. Use the corresponding Noto Bengali face for Bengali digits.
* **Diverse** duplicates 16 examples per cell exactly. On the other
  16 replace Noto Sans with Lato or Noto Serif with Liberation Serif
  in the Latin runs only. Use the same weight as the original. Keep
  Bengali font, target, baseline, starting origin, paper, canvas, size,
  ink and all optimization settings paired.

Shape actual runs with RAQM at natural width. Any invalid pair
(clipping, insufficient contrast, location failure, identical changed
crop, duplicate, inadequate frames including CTC repeats at maximum
shrink) is redrawn as a pair. Log reasons. Font changes can shift
following glyphs and affect crop widths and frame counts. These are
part of the treatment. The additional fonts also occur in development,
so report Noto and added faces separately. This does not test
generalization to unseen font families.

## Training and observation

Reuse the [study 54 fit](ALPHA-FIT.md), including the exact 73,728
rehearsal examples, syllable-27 initialization, frozen cuts, fourfold
weight on 9,177 Latin lexical examples, optimizer, augmentation,
schedule and final checkpoint only. Each fit sees 86,016 examples per
epoch, 192 per batch for 2,688 steps. Discard the old monitoring set
before fitting. Supply only eight new arrays and the stage summary
alongside the original training assets in isolated GPU containers.
Train Noto then Diverse at 1217, reverse at 1218, then Noto first at
1219. Verify identical initialization, cuts, labels, shuffled orders,
weight and random-state digests within each pair. Seal all six
checkpoints before observing any development image.

Use the unchanged field observer with no joins or score threshold,
one word per caller rectangle, predicted extent and literal text.
Require one located word with IoU at least 0.5. Missing, unaligned or
misplaced answers fail the corresponding exact endpoint. Use batch 32
in digest order. Run the study 54 ordinary rehearsal diagnostics on
the same models after sealing. They are repeated controls.

## Primary decision

The primary endpoint is Diverse minus Noto in percentage points of
**exact naturally spaced multi-letter fields**. Average all three
lettered views, active face combinations and three seeds within
each source, then average over 480 sources equally. Keep all views
and models together in 2,000 paired bootstrap draws of sources using
NumPy PCG64 seed 6301. Report the percentile 95% interval, gains,
losses and individual seeds. Call the effect consistently positive
here only if the lower bound is above zero and all seed differences
are positive. This interval describes source variation conditional
on these three fits. It cannot measure training variance.

Separately report numeric-only, condensed, focal digit, joint exact
across all lettered views, prefix zero and script errors. Examine
movement of a letter and width changes within the same sources.
Count wrong answers scoring at least 0.99. Inspect losses of previously
correct digits and ordinary words regardless of any aggregate gains.
No threshold tuning, best-seed selection or deployment.

### Pre-fit audit and replacement

An independent audit found 284 unintended longer zero prefixes in
the draft. The generator fixed the first retained digit without
checking the next one. Withhold that entire draft before fitting.
Version 2 constrains both retained positions, even when the letter
occupies slot two, and checks the exact prefix on every proposal.
Redraw assignments and numbers with a new version seed. Exclude the
first draft's eight digest lists as well as the original inventories.
Draft receipt SHA-256 is
`76006c31b2bc561670c782b466b3cc0082f25d38315829e20a85cfd64fcf2225`.
No change to the endpoint, development inputs or optimization.

## Reviewed inputs

The replacement in `type63b-train` has summary SHA-256
`9be9fb5727995d5c09389270f9a79a7480b3c00fbfed067227feed6b21d314f0`.
All 3,072 designated prefixes have one leading zero, including 200
with a letter in the second slot. The 37,807 proposals yielded
12,288 eligible codes, with no subsequent redraw for rendering.
An independent CPU review checked 89 baseline digest lists, 384
cells, actual script runs and both training arrays. No detected
overlap. The shortest CTC alignment margin after maximum shrink was
15 frames. Training and development overlap in length at 11.

In the 6,144 changed pairs 3,268 Diverse crops have more frames,
1,348 fewer and 1,528 the same. The other 6,144 are identical.
Pre-normalization width exceeds 248 on 720 Noto and 833 Diverse
examples. The arrays have the same order and targets. The
[fit seal](../../eval/type63_seal.py) checks the complete panel,
per-file hashes and original study 54 optimization streams before
the [blind observer](read_type63.py) can accept a model list.
