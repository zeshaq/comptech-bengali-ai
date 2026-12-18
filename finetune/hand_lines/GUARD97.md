# Can learned handwriting margins stay inside the original width budget?

A corrected crop can exceed the recognizer's width limit. Keep
[the earlier page transfer trial](../../results/MARGINS88.md) closed.
This separate, retrospective CPU replay uses only the [study 79
archive](MARGINS79-RUN.md). No new selection from user pages, GPU
observation, image manipulation, model update or change to Reader.
The detector and text reader already trained on these pages. This
is an engineering check inside training data.

## One geometry rule

Compare three fixed routes for every original detector proposal.
Preserve its ordinal and page, including extras and unlinked rows.
Base always takes the original rectangle. Learned always takes the
earlier average edge correction. Guard takes Learned if its supported
bucket is no larger than Base's bucket, or if it is supported while
Base is unsupported. Otherwise use the entire Base rectangle.
If neither fits, retain the original geometry and report the unsupported
row. No text, confidence, references, aspect labels or second OCR
pass enter the choice. Never add pixels, squeeze a line, combine
readings or change a reference link.

Use the original height 48, nearest-even rounding of the natural
width with minimum one, 16 columns of side padding in total and
buckets 512, 768, 1,024, 1,280 and 1,536. Check all threshold cases,
including ties, and prove the coverage and width invariants for
every pair of width classes, with unsupported as a separate class.
On the original pairs, report positive and negative support changes
at each of the five ceilings. These are geometry stress tests only.
Do not choose a bucket from those results.

At the full ceiling, count padded columns, CTC frames and occupied
batches by width across all proposals with no deduplication. Use
ordered batches of up to 32 per width and count tail items. Also
report the hypothetical column budget if tails were padded to 32.
These are arithmetic workload measures per reader. They exclude
detector cost, edge prediction and transfers. No speed, memory or
live inference claim follows. Rebatching could change raw readings.

## Evidence and comparison

Verify the original source, model, inventory, observation and decoding
receipts before computing the three routes. Seal the complete ordered
choices and cost counters before the score step can read transcription
references. Replay the geometry decisions, bind each choice to the
original raster, slot and prior-decoded reading and reproduce the
earlier controls. Use the same 80 pages in the 20 training folders
ranked 41–60. Other than checking the original receipts, keep other
page populations closed. Retain all detections for the 75 fully
linked page readings and the original Base assignment at IoU ≥0.50
for 1,405 linked lines. Fresh assignment counts are diagnostics.

The primary measure is Guard minus Base in grapheme error percentage
points across the fixed lines. Report Learned minus Base and Guard
minus Learned, complete and literal lines, word and code point edits,
conjuncts, digit strings and values, inventions, support, geometry
and page counts. Include gains and losses. Use the same 5,000
paired draws of 20 whole folders with replacement as study 79,
PCG64 seed 7901, linear percentiles. Reuse its word, normalization,
geometry and scoring definitions. Require an independent check.

A future comparison requires strictly negative upper primary limit,
no loss of Base support at any ceiling, no increase in padded input
columns on jointly supported pairs, no reduction of matched boxes,
exact lines, correct conjuncts, correct digit strings, digit values
or exact pages, no increase in invented digit lines or page grapheme
edits, all relative to Base. Account separately for the column cost
of newly supported rows. A pass would justify a new test on authorized
independent data. This test cannot authorize transfer or deployment.
