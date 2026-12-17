# CPU search comparison on synthetic handwriting logits

This checks the cost of the twelve raw paths in the [line study](DECODE.md).
The CLI generates all inputs internally. It reads no handwriting, models or
training labels. No service or previous benchmark is changed.

## Method

[The C++17 implementation](portable_beam.cpp) tracks blank and nonblank
log mass separately for the 16 best prefixes. It enumerates all 165 channels,
adds the language term only on extension and merges an extension into its
existing prefix before pruning. Equal float64 scores favor shorter prefixes,
then lexicographic unsigned IDs. The four-thread arm divides independent
frame matrices among the calling thread and three workers. It preserves
each matrix's serial arithmetic and restores results by index.

[The wrapper](portable_beam.py) uses the [frozen Python control](ctc_beam.py)
for FP32 greedy paths, float64 normalization, averaging frame probabilities
and fitting the prior. Both implementations use identical suffix weights.
Python supplies contiguous blocks of 1–32 finite FP32 triples with 128, 192
or 256 frames and 165 channels. The native interface checks counts, history
keys and numeric range. It accepts up to 128 matrices of 1–256 frames and
500,000 histories. Log weights may reach magnitude 1e40. Impossible emissions
use negative infinity and every frame must have a possible channel.

C++ uses the standard library only. The measured Linux x86-64 build pins
G++ 13, compiler helpers, flags, source, control and library by digest.
A fresh private build under `/tmp` disables fast math and FP contraction.
The wrapper loads only its checked build by absolute path, then removes the
directory on exit. Another toolchain requires a separate reviewed build and
numerical checks. Floating-point rounding can break near ties across math
libraries. The tests compare ranked paths to the log-domain control, including
repeats, unsigned ties, tiny masses, extreme FP32 logits and a 256-symbol path.
A changed winning path invalidates the timing run.

## Run the synthetic check

From the repository root with NumPy available, run the following commands.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest discover -s finetune/hand_lines -p 'test_*beam*.py' -v
private=$(mktemp -d /tmp/beam-timing.XXXXXXXX)
python3 -B finetune/hand_lines/benchmark_beam.py "$private/receipt.json"
```

The [harness](benchmark_beam.py) pins seed 121756, hashes of the blocks and
prior, and the 288 winning paths from the Python pilot. One run uses eight
synthetic triples per width and a character model fit on 256 invented
sequences of 48 IDs. Warm each arm on the first line. Then time all three
arms once per round in all six orders. Each timed interval starts with
packed logits and includes block validation, normalization, mixture, greedy
paths, eight beam searches per line, thread creation and joins, and conversion
to ID lists. Hashes, warmup, fitting, packing the prior, compilation and file
I/O are outside the timed interval.

## Synthetic results

The sealed replay on a Xeon Gold 5420+ with 112 logical CPUs available,
Python 3.12.3 and NumPy 2.5.5 matched all 288 paths in every arm and round.
The table shows median wall time for 24 lines, throughput from that median,
and the median and range of paired Python time divided by arm time.

| CPU implementation | Seconds | Lines/s | Paired speedup |
|---|---:|---:|---:|
| Python reference | 3.042 | 7.89 | 1.00× |
| C++ one thread | 0.822 | 29.20 | 3.84× (2.87–4.33) |
| C++ four threads | 0.311 | 77.14 | 9.83× (9.19–10.41) |

Fitting, packing and building took 0.168, 0.076 and 0.719 seconds.
Private receipt SHA-256 is
`239fc6666b2017059a6637565f65f229cd45fa7b1795e631f9541b8db72b7dbe`.

These timings reuse the same invented logits. They cannot estimate service
latency, model accuracy or throughput on real emissions. The next comparison uses
the following predeclared protocol on cached internal development logits.

## Internal replay protocol

Use the same source, pinned toolchain, search, arm sequence and timing
boundaries as the synthetic check. Restrict this replay to the existing
[training diagnostics](DECODE.md) and machine-readable training labels
for the same character prior. Preserve [source attribution](DATA.md).
No new recordings, user documents, external partitions, model training
or GPU predictions enter this measurement.

Verify the original inference receipts and hash every emission array.
The sealed Python output summary is
`0efbfebda72b6eb2f52ada257f3c9a29c512289471a7a0f8fdd5961e3fd7a7ab`.
Bind expected outputs to its raw ID trace digest before measuring.
Stack the three FP32 inputs for each line in seed order. Use widths
512, 768 and 1,024 with 242, 394 and 66 lines in original slot order.
The 24 batches retain their final 18, 10 and 2 lines respectively.
Fit the four-gram only from the 11,234 integer training rows. Reject
changes to any input, prior or winning path. Seal fingerprints before
starting timing. Each of 18 passes must match all 8,424 original paths.

Report wall times and paired ratios in all six arm orders. The primary
contrast is Python divided by C++ four-thread elapsed time, paired by
round. Report also C++ one-thread, lines per second based on median
wall time, one-time costs and thread settings. Pin the process to four
distinct physical cores on one socket and keep BLAS threads at one.
No accuracy claims follow from this timing comparison.
