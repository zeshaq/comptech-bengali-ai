# What changes when both handwriting crops use the same source pixels?

The [paired comparison](../../results/PAIRED101.md) found 31 lost
and 17 gained conjuncts on 697 unchanged detection matches. Changing
a rectangle changes the source pixels, their position in the input
and the sampling grid together. Compare four readings in a fixed
order to separate the change in transform on shared source pixels
from the two changes in the surrounding pixels.

This is a diagnostic decomposition of a known result. Use only the
33 grayscale pages, detector rectangles, guarded rectangles, three
Both checkpoints and searches from [study 98](GUARD98-RUN.md).
Use the existing BN-HTRd v4 training scans by Md Ataur Rahman et al.,
CC BY 4.0, with the [same processing and exclusions](DATA.md).
All inputs, links, outputs and tensors remain private. No tuning,
new labels, selection, Desktop files, GPU or external services.

## Four readings per proposal

For each of 705 ordered proposals, take B (the original Base box)
and G (the selected Guard box). Intersect the two half-open source
rectangles on the original page. Require a nonempty intersection.
Use white level 255. Preserve every shared grayscale value exactly.

1. **B** keeps the entire Base crop.
2. **BC** keeps the Base rectangle and replaces pixels outside
   the intersection with white.
3. **GC** keeps the Guard rectangle and replaces pixels outside
   the same intersection with white.
4. **G** keeps the entire Guard crop.

Apply the mask before the existing height-48 LANCZOS resize and
eight-pixel left placement. Retain each rectangle's natural width,
padded width and full time axis. B to BC tests removing the Base-only
pixels with the Base transform fixed. BC to GC changes the transform
on common content. It includes scale, translation, sampling at white
borders, rounding, padding and sequence length. GC to G restores
Guard-only pixels with the Guard transform fixed. Even blank margins
can contain paper texture. A white edge can affect interpolation.
This sequence cannot isolate any one transform effect, recover ink
outside both boxes, identify which pixels represent the intended line,
or assign unique causes when the changes interact. It tests one order
of interventions. Never use the masked crops as candidate corrections.

## Checks before scoring

Recreate the full B and G observations from the authenticated blind
grayscale pages. Require pixel and padded byte identity. Keep the
original 1,409 raster slots in their exact order, including the 407,
836, 162 and four slots at widths 512, 768, 1,024 and 1,280. Replace
the relevant slots by BC and GC. Shared slots must permit identical
interventions. Leave unused Learned slots unchanged. Do not sort by
new hashes or collapse identical bytes. Keep provenance out of the
blind input directory. Verify the build independently, including
each unchanged slot. Bind the new inventory by SHA-256 before use.

Use [the CPU schedule](GUARD98.md) with the same batch sizes including
the tails, four threads, deterministic FP32, seeds 1217 to 1219 in
order, and an invented repeatability check. In a separate process
sequence reproduce all original observer files except time and
runtime receipts with the unchanged observer. Compare all unchanged
masked-run inputs against their original slots and check all three
corresponding logit arrays byte for byte. Stop interpretation on drift.
Freeze all emissions before decoding. Require exact agreement on all
12 paths per slot between full-scan compiled and Python search, using
the same beam and fitted prior, before scoring. Authenticate both
original endpoints against studies 98 and 101.

## Accounting

Use only the 697 matched linked detections with identical page,
annotation and detector ordinal in B and G. Report all other counts
separately. Never rematch after masking. The main diagnostic is the
number of the 31 endpoint conjunct losses which change **only** in
the middle contrast with the character prior. For each reference
conjunct write four correctness bits in B, BC, GC, G order using
[the original alignment and tie checks](PAIRED101.md). On endpoint
losses the four possibilities are 1000, 1100, 1110 and 1010. Report
all four and the corresponding gains, plus all patterns on unchanged
endpoints. Count patterns forced under all optimal alignments and
those merely possible. Include the separately computed lower and
upper net changes. Do not add possible counts as if they were joint.

Reconcile all three adjacent contrasts with the endpoint change
for grapheme edits, exact lines, digit strings and decimal values,
invented-digit lines and conjunct totals. Show gross gains and losses,
the less familiar wording group and complement, and fixed versus
changed padded widths. Report the plain beam descriptively. Preserve
the complete original comparison and account for masking changes on
both sides. Use independent reconstruction before interpreting counts.
The result concerns already inspected diagnostic material. It cannot
change the acceptance decision, establish population frequencies or
authorize a new route.
