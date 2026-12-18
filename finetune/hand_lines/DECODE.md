# Do alternative CTC paths improve original handwriting models?

The [logical-order pilot](../../results/HAND-LINES.md) has already
exposed aggregate development errors. This follow-up explores fixed
decoders on those same **internal training diagnostics**. Freeze the
models and decoding choices before collecting new emissions. No
external validation or test partition, language model, grammar or
recognized text enters fitting.

## Sources and controls

Use only the three logical models keyed by seeds 1217, 1218 and 1219
in lock `2e76ae432db648b53bbfbbdd34331f650c5787f124492c2a27f6077b8c1a0d01`.
On the same L40S restore the [previous inference](read_line.py) batch
order, input arrays, warmup, precision, FP32 execution and width buckets.
Save all 165 FP32 logits for every frame including margins. Retain all
702 line inputs in their original order. Reject nonfinite emissions or
any change from the recorded greedy paths. No vocabulary, writer tag,
reference, fit labels or older output goes into this GPU run. On the
workstation bind all three private arrays to their inference receipts,
model and source hashes before scoring. Keep decoded symbols and
emissions outside Git.

## Methods fixed before collecting logits

For each line decode each individual seed, then the equal-weight
arithmetic mean of their **per-frame probabilities**. Use float64
log-softmax and probability arithmetic on the CPU. Check all three
individual greedy paths against the original FP32 argmax. Compare
these three methods for each source.

1. Greedy argmax with ties to the lowest ID. Collapse adjacent repeated
   predictions and remove blanks.
2. CTC prefix beam search, width 16. Sum path probabilities for each
   prefix, keeping paths ending in blank and nonblank distinct. Consider
   all 164 nonblank labels and blank on every frame. Merge before
   pruning and break ties deterministically.
3. The same beam with a character four-gram learned solely from the
   11,234 fitting rows of integer logical targets. Reset context at each
   line break, retain spaces, do not add start or end symbols. Add one
   to each unigram count over all 164 nonblank symbols. For contexts of
   lengths one through three interpolate the observed counts with four
   samples from the suffix distribution. On each actual prefix extension
   add `0.20 × (ln P(next | history) + 3)` to its log score. The
   fixed bonus offsets part of the length penalty. Do not reward blank
   or repeated frames that do not extend the prefix.

Retain unexpected markers during search and apply `order.logical` once
to the final collapsed symbols. Preserve all readings, including
malformed signs, unrecognized characters, punctuation and digits. Use
small enumerated examples and artificial tie cases to check the decoder.

## Measurements

The primary comparison is **ensemble acoustic beam minus ensemble
greedy** in grapheme error percentage points on the 564 lines passing
the [wording filter](DATA.md). Changing greedy to a beam on a single
model, averaging three models and adding the four-gram are separate
effects. For the ensemble report the language model relative to the
acoustic beam, and the ensemble greedy relative to the pooled individual
greedy rate. Give all individual seed results including the two beam
methods. Describe changes on the complementary 138 and all 702 lines.
Preserve the unknown code point line. Count gains and losses of exact
lines, digits including script and conjuncts, and invented digits even
when grapheme totals improve. Use the original scorer and the same
joint resampling of eight writer folders. Treat uncertainty as
descriptive. Repeating a source image with three seeds adds no new
writer evidence.

Record GPU memory, preprocessing and batch time, transfer size and
CPU decoding cost separately. A multi-model or CPU search gain has
to justify its cost in any later candidate test. This internal test
cannot establish that tradeoff on live documents. No model selection
on protected data, service change or text correction is authorized.
