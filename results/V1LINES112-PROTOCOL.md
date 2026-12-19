# V1 Lines 112 protocol · PaddleOCR v1 on line crops the scratch reader has read

Written on 19 December 2026 before PaddleOCR v1 read any crop of this
panel. This is a development measurement. It cannot qualify a model
and is not the proposed [pilot test](../docs/ACCEPTANCE.md). The owner
allowed lab-only testing of this package on 19 December although its
licence is CC BY-SA. See the [decision log](../docs/DECISIONS.md).
Nothing leaves the lab.

## Question

[PaddleOCR v1](../docs/MODEL-OPERATIONS.md#gateway-eligibility) returns
one line of text for a line image, without word positions or scores.
Before anyone builds word evidence for it, is its text on printed
Reader crops good enough to be worth that work? Two cases matter: as a
printed reader on sharp pages, and as a second look on blurred pages
where the frozen scratch reader changes numbers.

## Fixed before the read

| Item | Choice |
| --- | --- |
| Crops | The 5,400 blind line crops of the locked [Blur 111](BLUR111-PROTOCOL.md) panel: 48 new pages in ten captures, prepared by the pinned Reader revision. The frozen scratch reader reads them once in that study. |
| Model | `zeshaq/comptech-paddleocr-bangla` at revision `89dff80b34cb7c70e914d75deb67d3ab414a3c02`, checked file by file by the unchanged [benchmark script](../scripts/bench_ocr.py). |
| Call | One crop per call. The model sees the image and the prompt `OCR:`. Greedy decoding, at most 256 new tokens, seed 42. Run by the [offline job runner](../docs/OFFLINE-JOBS.md) on one reserved L40S with no network. |
| Comparison | The frozen `syllable-27` reader's words on the same crops, joined with single spaces into one line of text. |
| Reads | One. No prompt, crop or decoding change after it. |

## Scoring, text only

v1 gives no positions, so neither reader is scored on position here.
The figures for the scratch reader can therefore differ from its
positioned scores in the Blur 111 report.

1. A reading is put in Unicode NFC and split on white space. Nothing
   else is normalised. Digits keep their script.
2. A line is exact when its words equal the reference words in order.
3. Reference words are aligned to the reading in order by longest
   matching runs. A reference word counts as read when it has an equal
   partner. Reading words without a partner are extra.
4. A page is exact when all its lines are. A page has a numeric error
   when a reference numeric word is not read, or when an extra word in
   the reading is numeric.

## Reading the result, fixed in advance

`sharp` means `png`, `jpeg48` and `noise` together. `knee` means
`blur085`, `blur095` and `blur105` together, 144 pages.

1. **Printed reader.** On `sharp`, v1 reads at least 98% of words and
   at least 99% of numeric words.
2. **Second look.** On `knee`, v1 has at most half as many pages with
   a numeric error as the frozen scratch reader.

Either line is a reason to consider building word evidence for v1 and
nothing more. If neither holds, v1 is dropped for printed pages on
this evidence.

## Counts, for both readers and every arm

Lines exact, words read, numeric words read, extra words, empty
lines, exact pages and pages with a numeric error. For v1 against the
scratch reader: lines, numbers and pages that both read, that v1 lost
and that v1 gained. v1's truncated readings, time and GPU memory.

## Stop condition

One read on one reserved L40S, one report and one independent review.
No rerun. The proposed 500-page release set stays sealed.

## Known limits

The pages come from the generator family the scratch reader was
trained on, which favours it. v1 was adapted on handwriting and sees
full-width crops of about 50 pixels in height. Text-only scoring
cannot show whether v1's words could be placed on the page. One
prompt, one panel, synthetic captures, easy single-script numbers.
