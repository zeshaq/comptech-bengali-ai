# Exact CPU replay of 12 handwriting paths per line

**Median paired speedup was 8.16× on four CPU threads** with the
[portable C++ search](../finetune/hand_lines/PORTABLE-BEAM.md).
All 151,632 returned paths agreed with the original Python results.
These are warm search times on cached model outputs. They exclude the
GPU, document preparation and transport.

## Fixed comparison

The [line decoder study](HAND-BEAM.md) stored 702 lines from the
training partition of [BN-HTRd v4](../finetune/hand_lines/DATA.md).
Each method took three FP32 arrays per line and returned twelve
collapsed ID sequences before conversion to logical order. Each of
18 timed passes included 8,424 paths over 24 batches. The final
batches for widths 512, 768 and 1,024 retained 18, 10 and two lines.
The six possible execution orders each ran once after warmup.

Run on a Xeon Gold 5420+ under Linux, Python 3.12.3, NumPy 2.5.5,
G++ 13, with CPU affinity 4–7 on the same socket. OpenBLAS, MKL and
OpenMP thread counts were one. The C++ code starts its own workers
for the four-thread pass. The [timing harness](../eval/line_timing.py)
includes validation, probability conversion, mixture, four greedy and
eight beam paths and conversion to lists. The prior and additive
weights were the same for all methods. File access and hash checks
are outside each interval.

| Implementation | Median seconds | Lines/s | Median paired ratio | Range |
| --- | ---: | ---: | ---: | ---: |
| Python | 71.00 | 9.89 | 1.00× | 1.00 |
| C++ one thread | 21.51 | 32.63 | 3.29× | 2.98–3.41 |
| C++ four threads | 8.64 | 81.23 | 8.16× | 7.61–9.01 |

Ratios compare Python and compiled times within each round. Throughput
divides the 702 lines by median wall time. For reference, compilation
took 0.711 seconds, fitting the prior 1.129 seconds, packing it 0.105
seconds and preparing the batch arrays 0.232 seconds. The measurements
reuse the same emissions. They establish output parity and timing for
this machine and these cases. They do not estimate fresh page latency
or speed on a different CPU.

## Verification

An independent audit checked 512 brute-force rankings to within
3.56 × 10⁻¹⁵ in score and 29,856 ranked alternatives on 1,920 random
cases, including sanitizer runs. All winning paths on the full internal
panel matched. The remaining research question is how much CPU time
is needed if only the ensemble result with the prior is requested.
Keep the full search as a numerical control.

| Private artifact | SHA-256 |
| --- | --- |
| Input and execution lock | `2b89909be648041d1b64c40c2816cc51f209572633c3bf4815e9f536651b3492` |
| Timing receipt | `633caa5affa17e45cdeae2985e8d2accd1ae1a1071d2e5fa4700fbef21e184f7` |
