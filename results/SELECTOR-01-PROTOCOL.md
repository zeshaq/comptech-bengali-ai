# Selector 01 and document CPU protocol · 26 December 2026

Use only pinned Real 118/119 development evidence. Leave held-out books,
new model calls, gateway configuration and live routing untouched.

## CPU preparation

Hypothesis: 32 CPU processes improve throughput over one at identical
output. Use the 2,459 real grayscale line PNGs from the development
manifest, one pass per count. Time file read, hash validation, full PNG
decoding, fixed thresholding at 160, horizontal ink projection and output
digest. Measure crops/s, host p95, maximum process RSS and I/O wait.
Use serial then 16 then 32, split parallel work 5 to 3. Stop on order
or digest mismatch, clock skew over 100 ms, missing I/O or 20% wait,
throughput loss or less than 5% gain. No OCR inference in this timing.

## Reference-free routing

Hypothesis: selective fallback improves exact word matches by at least
one over Muse without losing matched numbers, adding extra words or
numbers, or reducing numerically sound pages. Permit at most one
additional archived reading per five crops per page, rounded down.
Compare Muse, both readers on every crop, and selective fallback.
Prioritize replacement characters, then four identical adjacent words,
then empty primary readings. Break ties by crop order. Only substitute
a fallback containing at least two Bengali words, no replacement or
loop and no numeric tokens in either reading. Preserve primary text
and flag conflicting numeric evidence for review. Report actual
substitutions, referrals, simulated calls and unmatched output.
Use the Real 114 page scorer after replay and verify the single-reader
and archive pins through Hybrid 01. Stop on any mismatch.

This is an engineering regression on previously examined development
sources. No threshold tuning, training, calibration, qualification or
live routing decision. Require separate cleared sources and matched
cost and numeric safety controls before an effectiveness claim.
