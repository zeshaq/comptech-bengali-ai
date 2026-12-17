# Matched ordinary spacing study 59

## Before rendering or fitting

Test whether varying the spaces in otherwise identical, centered receipt
lines improves ordinary word boundaries while retaining the distinction
between one wide identifier and two adjacent identifiers. This is a new
synthetic development experiment. No routing, model selection, threshold
search, private documents or prior test examples enter it.

### Equal training exposure

Both arms replay the 63,370 original contextual training views and all
8,192 [Expanded code views](../finetune/printed_words/TRACKING.md).
Add 1,024 fresh ordinary lines with four presentations apiece. The
control repeats each compact view four times. The varied arm instead
uses compact, middle, narrow and uneven in order. This tests the entire
spacing mixture, including its different distribution of average widths.

Within a line preserve every word, glyph raster, font, scale, baseline,
tone, canvas and background. Center the ink block in the same canvas.
Only whole-word translations and the associated change in ink span
are allowed. Check all four original-coordinate masks, gap count,
ordered ownership, flags, padding and non-spacing geometry before fit.
Keep only fully valid **training groups**, drawing replacements in their
assigned stratum and accounting for failures. Preserve the 51-candidate
maximum. The private training ledger stays on the workstation.

Use the frozen narrow encoder, contextual head, initial state, batch
256, 14 epochs, seed 1217, AdamW schedule and nonnegative cut rule
from study 52. Verify equal permutations, targets and valid positions
for all 75,658 line presentations per epoch. Only the new supplemental
gap masks, numerical geometry, flags, offsets and receipt may accompany
the earlier training arrays. No recognition inputs enter the fits.

### Separate grouped development

Cross four Noto Sans/Serif faces and weights, four type sizes, four
paper conditions and four code-script patterns over 256 independently
drawn groups. Each group has Bengali, English, mixed and ordinary
numeric receipt bands. Use reusable ordinary terms, invented compounds,
variable word positions and non-code numbers, including purely decimal
words. Render the same four ordinary spacing conditions on each band.
Place narrow spaces in varied slots. Generate paired one- and two-code
intents at two pitches with identical glyphs, equal outer width within
pitch, and a variable slot among other words. Include one blank per
group, half plain and half with a detached rule. Freeze all inputs
independently of outcomes. Keep all development foreground and reading
failures in the denominator.

Run each of 5,376 distinct bands once per method and reader. Only
anonymous L-mode PNGs and the five-key input manifest go to inference.
Cross the four ordinary layouts with the four code views in the local
page maps. Each of the 4,096 pages uses one band of each kind in the
same shuffled order within a group. The maps preserve the original
boxes under vertical placement. These pages test provided line crops.
They do not test discovery of lines on a page.

### Integrity and endpoints

Use new source and image plans and pinned Noto files under SIL OFL.
Screen prior material only through pinned opaque inventories, including
the study 52 and both study 54 editions. Separate training and
development by SHA-256 first byte, respectively 0–95 and 128–159,
for lexical families and literal and zero-stripped decimal sequences.
Protect both code halves and their union, plus ordinary numeric words.
Check aliases padded to 24 digits against earlier inventories, and
verify disjoint labels, families, values and PNGs across the two new
splits. Reused components or fonts and gaps in older inventories limit
any generalization claim.

Measure exact ordinary partitions per distinct band before reading,
counting every missing and extra cut. Report by spacing, language, face
and word role. Preserve losses as well as gains. Separately report
genuine pair separations, joins, single-code splits, numeric-boundary
errors and both negative types. Use the same three frozen mixed readers
and study 52 ordered geometry and NFC exactness endpoints, including
misses, extras and unchanged-box checks. Report complete ordinary lines,
placed words and full pages with every positive band correct and no
negative emission. For paired intervals resample 256 whole sources
2,000 times with NumPy PCG64 seed 5901, pooling all views, page uses
and reader seeds within a draw. Never treat the reused bands or seeds
as independent observations. Require independent review before fitting.
