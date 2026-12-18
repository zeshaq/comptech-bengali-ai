# Load a frozen decoder without training labels

The [joint benchmark](TRIPLE77.md) rebuilds a character model from
integer training sequences on every process start. A different startup
path should allow observation and later decoding on a worker that has
no access to the target arrays. Keep recognition weights, the logical
marker rules, the 16-path beam and the character weights fixed.

Export the already specified study 61 prior once on the private CPU
workstation from its sealed training IDs. Do not use source images,
text files, observations or a new fit rule. Store exactly the bytes
covered by the previous fingerprint. Use the ascending little-endian
unsigned 32-bit context keys followed by row-major little-endian FP64
terms for 164 nonblank labels. A key represents zero to three nonblank
channel IDs packed in big-endian order. Reject any digest other than
the existing SHA-256
`f1e04dc0970f91ae12280d6de238811735225911047761ffd4b3780811d27c72`.
Also require the exact bound-table digest
`16a6205b3c9f3b7045cfe2db288d7bd12ecf8cdde38aa14d295345a8c7b6d0c6`.
The file is a private derivative of the attributed [BN-HTRd training
set](DATA.md). Treat it as model weights. Do not ship, publish or
place it in a gateway. Its contexts can carry information about the
training text. No cross-host transfer is part of this test.

Measure two use cases separately. The native CPU decoder used with
the GPU only requires the bounded numeric tables. The offline audit
also needs the exact Python backoff lookup and portable tables.
For each, compare startup from training arrays against checked immutable
file loading. Include digest validation, parsing and all constructors.
Exclude interpreter and module import, file export, code compilation
and the subsequent decoder test. Hold threads at one and use a fixed
workstation CPU. Warm each path once. Then perform 12 ordered pairs
per use case with training-first on odd pairs and file-first on even
pairs. Clear unused intermediates between cases, outside the clock.
Report preparation separately, file sizes, medians, both order strata,
and saved time per load. Cached files measure warm operating-system
cache conditions. Do not extrapolate to process cold start or GPU
kernel speed.

Require byte-identical weights and bounds on every invocation. Compare
the complete backoff table including missing-key examples and make a
full native decoding pass on the study 77 fixed 702-row numeric input.
Check exact raw and logical digests. Require at least 1.20× median
paired speedup, 10 wins and faster medians in both orders for each
use case before recommending its use for repeated offline work.
Retain the prior builder and original decoder for fallback. No model
choice or new threshold follows from these data.
