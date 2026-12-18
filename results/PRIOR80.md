# Loading fixed character weights saved 1.68 seconds per native decoder start

Use the checked numeric weights for **repeated offline decoding on this
workstation**. Keep the original builder for reconstruction. Both paths
loaded exactly the same character weights, and all 702 decoded lines
retained their raw and logical paths. The weights file uses **3.89×**
as much disk space as the integer training inputs. The worker can load
this file without the training arrays. The file still carries learned
information about the underlying text and must remain private.

| Single-core preparation | Rebuild median | Load median | Median paired speedup | Build first | File first | Median paired saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native bounded decoder | 1,762 ms | 79.5 ms | 22.32× | 22.33× | 22.27× | 1,683 ms |
| Full offline verification | 1,650 ms | 92.0 ms | 17.03× | 14.80× | 21.59× | 1,551 ms |

Both methods passed the [predeclared checks](../finetune/hand_lines/PRIOR80.md)
with 12 wins in 12 pairs. The ratios use paired nanosecond times.
Native speedups ranged from 21.85× to 22.56×. Verification ranged
from 12.38× to 23.53×. Verification rebuild medians in the first and
second six pairs differed substantially (1,325 and 1,950 ms). The
corresponding file loads took 91 and 92 ms. Interpret each row on its
own. The native builder releases a temporary Python lookup before it
returns. The verification path retains that lookup.

The [benchmark](../eval/bench_prior80.py) used one CPU and one
library thread with a warm filesystem cache. Unrelated training on
separate CPU cores overlapped part of this run. A warmup for each
method preceded 12 alternating pairs. File reading, digest checks,
table construction and validation are timed. Imports, compilation,
the one-time export and the subsequent recognition check are outside
the clock. This measures only the cost of making the character
model available. In a long-running process it happens once. It gives
no GPU speedup, memory-saving or language quality estimate.

## What was checked

The [loader](../finetune/hand_lines/weights80.py) accepts exactly
22,556,240 bytes. The previous five pairs of length and target arrays
plus their manifest totaled 5,799,356 bytes. The new table has 17,140
contexts and 164 FP64 terms per context. It stores the exact bytes
covered by the previous character prior digest. It checks length,
byte order, context order, legal nonblank labels, immutable backing,
finite terms and the regenerated maximum bounds. The verification
path restores the original suffix lookup. No model-repository code
or object deserialization is involved.

All weights, bounds and reference terms matched. A second reviewer
independently parsed the bytes, checked all 17,140 rows, recomputed
the upper bounds, exercised 2,910 additional backoff cases and
recomputed both decisions from the ordered pairs. The raw and logical
output hashes matched the [joint benchmark](../finetune/hand_lines/TRIPLE77.md).
Those repeated inputs test identity only. Preserve the [BN-HTRd
credit and training restrictions](../finetune/hand_lines/DATA.md)
with this model derivative. There was no host transfer, application
change or deployment.

| Record | SHA-256 |
| --- | --- |
| Character weights | `f1e04dc0970f91ae12280d6de238811735225911047761ffd4b3780811d27c72` |
| Bounds | `16a6205b3c9f3b7045cfe2db288d7bd12ecf8cdde38aa14d295345a8c7b6d0c6` |
| Frozen loader | `d007a37cf808b5b27d1587810ba117293d686ff65bf07c633fbea7e36b16c01f` |
| Reference | `ba4a1d1f1215aedc619a3faf08ec5a4a7f7b1f1b7350535f95f3e503e4ee21d7` |
| Timing and parity report | `1966fbfdb58e929d2e6e98ffcbef7c50f540bdc97a3e19f17f79cde11368d922` |
