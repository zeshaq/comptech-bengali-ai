# Prep 115 protocol · the Reader's page preparation on real scans

Written on 19 December 2026 before the pinned Reader was run on any
page beyond the development probe recorded below. No model read
anything while this protocol was written. This is a research
measurement about page preparation; it is not a qualification of the
Reader and proposes no change to it. The finding will be sent to the
Reader project as a question, not a change.

## Question

On what share of real scanned pages does the pinned Reader produce
usable line bands, and how do its bands compare with the transcript's
lines?

[Real 114](REAL114.md) had to fall back to the scan-service segmenter
because the Reader's line finder fails on these scans: on 24
development pages it prepared 12 without error. That failure is a
finding about page preparation, and it deserves its own measurement
on every page of both splits.

## What was looked at before writing this

The development probe: 24 pages of the development split, sampled
every fifth page, run through the pinned Reader exactly as this
protocol fixes it. Its results, from the private probe record:

* 12 of 24 pages were prepared without error.
* 11 gave `model_input_size`. Every one carried a band hundreds of
  pixels tall — from a single band of 1,661 pixels on one page to a
  tallest band of 1,484 pixels — and produced no crops.
* 1 gave `too_many_lines`, with no bands.
* Of the 12 prepared pages, the band count differed from the
  transcript's line count by −24 to +5 lines; only 2 pages matched
  exactly; every band was at most 243 pixels tall; every band became
  a crop.

The segmenter probe ran the repo's own line segmenter on the same 24
pages: its band count was within 1 of the transcript's on 14 of 24.

Real 114's locked ledgers hold per-page segmenter band counts for all
1,159 pages — the development `pages.jsonl` and the test `ledger.jsonl`
under `$LAB/real114/` — produced by the pinned segmenter from the same
page images. No new run of any kind happened while this protocol was
written.

## Data and scope

All 1,159 pages of both splits: the 137 development and 1,022 test
pages of the dataset listed in the [README](../README.md#datasets-and-licences),
through the index that `eval/real114.py` builds from the dataset
root. The test split was segmented, locked and read under Real 114's
protocol; this study adds no text read. The pinned Reader's
preparation stage reads no transcript text and no model output — it
sees the page image only.

Real 114's set-aside rule does not apply here: every page of both
splits is in scope. The two-column and low-resolution pages are where
the Reader's preparation fails most, and setting them aside would
hide the finding.

## The pinned Reader and the run

The Reader at `~/comptech-document-reader` through eval's
`formats.pinned`, driven exactly as the development probe drove it:
render the page image, then `pages.prepare`, with a 20-second
deadline per page. A render failure is recorded as `Type:code` and
counted apart from the page errors; none occurred in the development
probe.

Per page the record carries: id, split, book, source and rendered
size, orientation, the page error or null, band count, transcript
line count, band heights — minimum, median and maximum — the count
of bands taller than 256 pixels, and crop count. The error kinds the
probe recorded are `model_input_size` and `too_many_lines`; any other
kind is recorded as it comes and counted on its own, never merged.

The harness (package P115-02) is built from the private probe and
must first reproduce it: 24 development pages, 12 prepared, 11
`model_input_size`, 1 `too_many_lines`. The run (package P115-03)
then executes it once per page on every page of both splits, on the
workstation under the pinned Reader, as the probe did. No rerun, no
refit.

## What "usable" means, fixed here

A page's line bands are usable when the Reader prepares the page
without error, its band count is within 1 of the transcript's line
count, and no band is taller than 256 pixels. Band heights are
measured on the rendered page image the Reader prepares; 256 pixels
is the height cap Real 114's crop rule applied, used here as a fixed,
model-free yardstick in that same rendered space, and ±1 is the same
match the segmenter probe used. The definition is fixed before any
run. It is a proxy for whether Real 114's crop rule could consume the
page, not a judgment on the Reader for other consumers. The report
gives the component shares too, so a looser reading of "usable" can
be checked against the counts.

## The comparison, fixed

The scan-service segmenter — `scan-service/app/segment.py` at SHA-256
`5ee06b3d70979e39920384434f793078056d0799b6d761c4f5180dabe2e6e74b`,
`segment_lines` — on the same pages, taken from Real 114's locked
ledgers (`$LAB/real114/dev/pages.jsonl` and
`$LAB/real114/test/ledger.jsonl`). No new segmenter run: the ledgers
are the locked artifacts of the pinned segmenter on the same images,
and re-running would duplicate work. Per page the report compares
Reader bands, segmenter bands and transcript lines.

## Reading the result

No pass/fail line: this is a measurement, and the finding goes to the
Reader project as a question.

1. The share of pages prepared without error, and the error-kind
   breakdown, by split.
2. The share of pages whose bands are usable under the fixed
   definition, by split and by book.
3. Bands against transcript lines: the per-page difference, and the
   shares exact, within 1, and further than 1 — for the Reader and
   for the segmenter.
4. Bands taller than 256 pixels: the pages and bands affected, and
   on error pages whether the tall band is a single collapsed band.
5. Where the two tools disagree most on the same pages.
6. Band height distributions — minimum, median, maximum — for
   prepared pages.

## Stop condition

One protocol, one harness check (the probe reproduction), one run per
page, one report and one independent review. No rerun. The
development probe's 24 pages are in-sample context and are never
recomputed as a result.

## Known limits

The development probe is 24 pages, and the test books were never run
through the Reader's preparation stage before this study — even here
it reads no text. The error kinds are opaque: `model_input_size` does
not say which model input overflowed, and this study records the
kind, not the mechanism. The transcripts' line conventions were not
verified against the printed page, so a difference of a few lines can
be the transcript's, not the Reader's. "Usable" is a proxy for one
consumer's crop rule. The two-column and low-resolution pages are
included, so the usable share understates single-column performance;
the report gives per-book counts. Nothing here speaks to reading
quality — only to page preparation.