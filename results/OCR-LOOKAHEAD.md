# Preparing the next OCR batch during GPU generation

**One CPU worker raised throughput 8.20% on handwriting and 5.30%
on print.** The next batch was prepared while the GPU processed the
current batch. All 12 matched pairs improved in elapsed time. All
prepared inputs, returned token IDs including padding, and output text
matched the serial control. Keep this option for repeated offline
sweeps with the same batch schedule.

The gain depends on a stream of work. The first batch still has to
be prepared and the last decoded. Single-image latency, concurrent
clients, service costs and response times in Reader were not measured.

## Design and resource budget

Follow the [frozen protocol](../docs/OCR-LOOKAHEAD.md) and use the
[greedy graph decoder](OCR-GREEDY.md) with a completion check each
step in both arms. Both use one persistent preparation worker.
The serial arm waits to submit the next job until after text decoding.
The other arm submits one job just before GPU transfer and waits for it
to finish before decoding text. The two threads never use the processor
or tokenizer at the same time. A serialized input hash remains inside
the primary timer in both arms.

A five-line smoke check preceded 24 fresh full processes on one L40S.
Each process performed one warmup and one measured pass. For
[BN-HTRd development lines](BN-GPU-SCHEDULING.md) use handwriting v1
at batch eight with 62 full batches and a three-line tail. For
[synthetic print](OCR-GPU-TRIALS.md) use the printed base at batch
16 for eight batches. Reverse run order in alternate pairs.
Do not combine timings for different panels.

| Pooled over six runs per arm | BN serial | BN ahead | Print serial | Print ahead |
| --- | ---: | ---: | ---: | ---: |
| Lines | 2,994 | 2,994 | 768 | 768 |
| Useful tokens | 67,824 | 67,824 | 15,126 | 15,126 |
| Elapsed seconds | 150.388 | 138.988 | 18.517 | 17.584 |
| Lines/s | 19.91 | 21.54 | 41.48 | 43.68 |
| Useful tokens/s | 450.99 | 487.99 | 816.87 | 860.20 |
| Batch p50 ms | 382.83 | 355.39 | 385.59 | 362.55 |
| Batch p95 ms | 629.93 | 582.39 | 392.73 | 393.62 |
| Worker seconds | 12.708 | 14.709 | 1.268 | 1.531 |
| Seconds overlapping transfer or generation | 0 | 14.508 | 0 | 1.365 |
| GPU generation seconds | 131.264 | 132.792 | 16.389 | 16.603 |
| Serialized hash seconds | 5.028 | 4.630 | 0.671 | 0.637 |
| Mean initial wait ms | 35.37 | 33.85 | 29.59 | 28.05 |
| Mean final drain ms | 363.46 | 358.40 | 356.75 | 355.66 |

Generation itself took 1.53 and 0.21 seconds longer respectively.
Overlapping CPU work saved 11.40 and 0.93 seconds of elapsed time.
On print, p95 actually rose 0.89 ms over just 48 batches per arm.
Subtracting the measured hash intervals yields estimated gains of
8.19% and 5.30%. This subtraction cannot reproduce running without
verification.

### Order sensitivity

Divide serial wall time by lookahead wall time within each pair.
Values over one favor preparing ahead. The pooled improvement above
uses total times. Order subsets use their respective pooled times.

| Panel | Pair 1 | Pair 2 | Pair 3 | Pair 4 | Pair 5 | Pair 6 | Serial first | Ahead first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BN | 1.0785 | 1.0864 | 1.0799 | 1.0796 | 1.0823 | 1.0855 | 1.0802 | 1.0838 |
| Print | 1.0514 | 1.0504 | 1.0558 | 1.0621 | 1.0452 | 1.0535 | 1.0508 | 1.0553 |

### GPU telemetry

| Panel | Peak allocated / reserved MiB | Peak sampled used / minimum free MiB | Mean utilization | Mean watts |
| --- | ---: | ---: | ---: | ---: |
| BN | 2,689.45 / 3,830 | 4,381 / 41,078 | 80.95% → 87.41% | 253.76 → 267.22 |
| Print | 2,331.70 / 2,692 | 3,243 / 42,216 | 86.76% → 88.79% | 242.03 → 246.31 |

Memory maxima matched across arms. Utilization and power use
samples from the measured windows at approximately 200 ms intervals.
Short bursts can be missed. Higher throughput and higher mean
power do not establish total host or system energy per document.

## Integrity and decision

All 852 timed batches retained their exact tensor and output identities
versus the controls. Neither model had empty or truncated answers.
The [workstation verifier](../eval/ocr_lookahead.py) checked the 12
full pairs against both previous interval-one runs for each panel. A
separate implementation verified the receipts, temporal overlap,
counts and timings. The 7,524 repeated line observations represent
627 unique input positions. This scheduling result supplies no new
accuracy evidence. Existing licences and offline restrictions apply.

| Artifact | SHA-256 |
| --- | --- |
| [Runner](../scripts/bench_ocr_lookahead.py) | `0b8bf16b5579fa3cce872822617a963550704fb7e5c3d4526b12bbbf864a4e67` |
| Verifier | `7a7514d567181e37cf696eb2ff3d09167c4bd85ffbe2678504d428cbda058e8f` |
| BN input manifest | `d7890705cf72796bdf5474e051e0127da9f6bf80e070691204f484259bdb9824` |
| Print input manifest | `0b661a7f76424fc1a42a588c293dc77c168be1b1d9db3fa06fc0c1ed59a89ee3` |
| Combined aggregate | `ea413e7284ccd10b97302244bb6c7b67a3d7fd21b209d686ae53336f5d35445a` |
