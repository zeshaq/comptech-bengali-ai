# Learning to distinguish a wide identifier from a pair of codes

A page with one widely spaced number can resemble a page with two
separate codes. Suppressing every cut [merges genuine pairs](../../results/READER-FIELDS.md).
Keeping every parent cut cannot undo a split. Test whether varying
spacing between the **digits** of training codes teaches the existing
contextual boundary head to distinguish these cases using only the
observed ink and the other gaps on the line.

## Fixed development comparison

The [development generator and endpoints](../../results/PRINT-TRACKING-PROTOCOL.md)
are separate. Its preflight showed that robust foreground has a
possible complete partition on every source. These are geometry
ceilings only. No development images, predictions or labels go into
fitting. Make **one** paired training comparison with two original
boundary heads. Freeze both before any recognition on this panel.

Use 2,048 invented training sources. Cross four licensed Noto families
and weights with eight type sizes, four script patterns and four line
templates. Generate four sources for each combination. Cycle through
Bengali, ASCII, alternating digit scripts and two blocks in opposite
scripts. Vary the position of the code among surrounding words, halves
of five or six digits, leading zeroes, repeated digits and repeated
halves. Keep each shape, baseline, paper tone, ink and typography
fixed across the four views within a source.

Use a separate renderer with randomized spacings. Place cropped glyph
masks on clean dark-on-light paper at their baseline. Write surrounding
words as whole shaped strings. In a compact single code choose a
within-code space near 7–14% of the nominal font size. In a tracked
single choose one near 17–29%. The two-code version has a wider
central gap. Distribute the same number of removed columns among
noncentral gaps so that both intentions have the same total width
within a spacing level. In particular use the same central width
for the tracked single and compact pair. Keep at least one empty
column between all digit masks. Vary gaps at the outer word boundaries
independently of the numeric label. No slot markers or true lengths
reach inference.

Check the full, two half and zero-stripped ASCII value keys, preserving
zeroes in the literal sequences. Require each hash first byte in 0–63.
Check new nonnumeric families in the same training range. The
[existing opaque guards](../../eval/print_tracking_keys.py) and
training-only uniqueness checks apply. Do not use any previous test
label or pixel. Only opaque digests can cross the split boundary.
Replay of the pre-existing training arrays is explicitly separate.
Require identical target counts and an unambiguous assignment of each
measured training gap to a word interior or boundary. Reject a failed
source as a unit and count failures. Verify all four views and their
ownership on the workstation. Transfer only gap masks, numerical
geometry, offsets, flags and their receipts for this supplement.

| Training arm | First two views per source | Last two views per source |
| --- | --- | --- |
| Compact | Compact single and pair | Repeat those same two |
| Expanded | Compact single and pair | Tracked single and pair |

Each arm adds exactly 8,192 line presentations to the identical 63,370
historical [context training views](../../results/PRINTED-LINE-CONTEXT.md). Reuse those
original frozen masks and labels unchanged. For the new training inputs
and both controlled inference arms use `RobustLine`. Preserve all older
fitting scripts, arrays and weights. Use the same frozen narrow image
encoder, 134 input features and 157,249-parameter contextual gap model,
seed 1217, original AdamW schedule with peak rate 0.002, batch 256,
14 epochs and no early stopping. Verify equal shuffles, initialization,
numbers of real and positive candidates and padding masks. Execute
Compact then Expanded on one reserved L40S. No training on errors.

At inference take nonnegative scores as cuts. Run the five paths of
the frozen evaluation with all three original mixed readers. Keep
their unchanged CTC scores, original boxes and reading order. Count
any score or text drift on identical boxes and charge every loss of a
previously intact pair. A development gain, even if repeatable, cannot
resolve two different meanings of identical pixels. Both ordinary
lines and genuine pairs must be checked separately before considering
the technique for a new page study.

## Fit and sensitivity check before development recognition

The two final fits are frozen at lock SHA-256
`398b011d3f949c2bb52c8bd5584c3de0ff4f00e92c5f890e5fb991f02db177d5`.
Independent reconstruction recovered all 8,192 training image digests
and 174,148 gap masks, numerical features and flags. The first attempt
to draw training numbers ran short of distinct leading-zero halves
also ending in a repeated digit. It produced no fit. In the completed
draw, a forced final repetition goes to the other half when the first
begins with zero. The four views within a group always agree on digits.

Before any recognition on the development panel, we checked a broader
definition of numeric overlap. Earlier opaque inventories can contain
only a literal form with more leading zeroes. For each of the two halves
and their concatenation, convert decimal digits to ASCII and left-pad
the stripped string with zeroes through length 24. Compare only digests
with the three existing numerical inventories in `print_tracking_keys.PINS`.
Neither direct nor stripped keys collided. Extra padding found possible
numeric equivalents on a half in 122 of 2,048 new training groups, 11
of 256 main development groups and 2 of 32 ambiguity controls. No whole
concatenation matched. The new train and development sets are mutually
exclusive even by stripped value. Only geometry features and boundary
labels reached these two new fits. Prior readers stay frozen.

Keep the full primary comparison and counts as specified. Also repeat
the paired measurement without the 11 entire main groups, including all
their ordinary lines and page variants. Report shape decisions on the
remaining 30 ambiguity controls separately. The sorted list of 13
affected group hashes, one per LF-terminated line, hashes to
`71600a82abad82379454fd675da5100470fd42ee3789403a5d5db56d53265e16`.
Keep these exclusions independent of outcomes. They cannot rule out
other similarities or overlaps with unlisted data.
