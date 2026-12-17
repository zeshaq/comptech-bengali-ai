# OCR adapter input timing · 17 December 2026

**One batch of CPU lookahead cut training time by 10.01% with
identical learned weights under deterministic Torch.** Use this
combination for reproducible comparisons on the tested setup. The
earlier default Torch runs below produced different weights, despite
identical inputs. Keep the serial mode as a reference.

## Deterministic full comparison

After the backward-pass investigation below, we ran two fresh processes
on the same L40S. Both used the original full fields recipe, order and
CPU input audit at `5237448`. The [deterministic entry point](../finetune/ocr_adapter/strict_training.py)
at `ea07a6c` required strict Torch algorithms with warnings disabled,
deterministic cuDNN without benchmarking and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Only CPU lookahead changed between
arms. Time includes 3,874 optimizer updates, 252 validation batches and
saving the adapter. It excludes startup and model loading.

| Mode | Seconds | Training images/s | Training input wait, s | Validation input wait, s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 1,212.17 | 25.56 | 135.64 | 6.53 | 10,916 / 19,256 |
| One batch ahead | 1,090.77 | 28.41 | 0.11 | 0.17 | 10,916 / 19,256 |

The CPU comparator verified the settings, manifests, ordered batches
and all 2,506,752 FP32 parameters by bytes. Safetensors files had
different SHA-256s but identical metadata and tensors. All losses and
target counts agreed exactly. Train NLL was 0.578185 then 0.405452.
Final development NLL was 0.365561 on BPS, 0.374494 on BN and
0.002240 on paper. Preparing training batches took 152.54 CPU-worker
wall seconds versus 135.50 in serial mode. Overlap hid most of that
work. This is one sequential pair on one device. An opposite-order
repeat would help separate timing variation from the measured effect.

## Full fields control with default Torch

The [current field study](OCR-FIELD-CONTRAST.md) uses the guarded BPS
training split, all 11,936 verified rehearsal lines and 512 paper
examples. We ran the base parent twice at `5237448` on the same L40S,
first serial, then with one batch of CPU lookahead. The separate CPU
audit matched ordered input tensors and target masks on all 4,126
batches. That covers 30,984 training and 1,992 validation image visits.
Both training processes matched the audited order. Both supervised
355,383 target tokens in each epoch.

| Input mode | Seconds | Training images/s | Input wait, s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| Serial | 1,163.69 | 26.63 | 149.14 | 10,869 / 19,208 |
| Prefetch | 1,034.29 | 29.96 | 0.24 | 10,869 / 19,208 |

Throughput rose 12.51% in this pair. The exact comparison failed.
Epoch one training NLL was 0.57827641834 for both runs, but validation
already differed on BPS (0.439653 vs 0.439768). Epoch two training NLL
was 0.405384 vs 0.405446. All 144 tensors differed, including 2,506,743
of 2,506,752 FP32 entries. Relative L2 difference was 0.007921 with
RMSE 0.00011924 and largest absolute difference 0.00095062. Comparing
tensors excludes Safetensors metadata order as an explanation. The
observed differences alone cannot identify their cause.

## Earlier intermediate split

This comparison tests training speed and exact reproduction of one
optimization run. The BPS training manifest is an intermediate revision.
An audit subsequently found more questionable glyphs on four source
sheets. Do not use these weights or losses to compare model quality.
Use the [current preparation instructions](../finetune/ocr_adapter/README.md)
for future training.

## Protocol

* [Training with CPU lookahead](../finetune/ocr_adapter/INPUT-PREFETCH.md)
  uses the existing trainer. Serial instrumentation and prefetch both
  ran at `55e57d0`. The uninstrumented reference ran at `8a296d9`.
  [Comparison code](../finetune/ocr_adapter/compare_inputs.py) at `93083aa`
  checks each file hash and compares all final FP32 adapter tensors by bytes.
* All runs started fresh from the verified printed base
  `1429249a4aff1455812af052e58701cf2462684c`. Each used rank 16 text
  attention LoRA, seed 1217, batch eight, AdamW, two shuffled epochs,
  validation after each epoch and the final checkpoint. There were 1,282
  updates and 252 validation batches. No test or Reader images were mounted.
* Each epoch used 3,065 BPS composites, 1,549 checked BN training lines
  and 512 generated blank controls. Validation used 401 BPS, 499 BN and
  96 generated blank examples. The training manifest SHA-256 for BPS was
  `18393a135070805cd4e2a19146043a4736c09d41f3a640046f123f846d8c4c08`.
  All six manifest pins are in the [trainer](../finetune/ocr_adapter/train.py)
  at the measured revisions. All referenced images passed hash checks.

## Input identity

An isolated CPU audit replayed all 12,244 training and validation image
visits in each mode. The global Torch CPU, NumPy and Python random states
did not change during encoding. Every batch boundary and input identity
matched. Feature and target-mask bytes matched including shapes, dtypes,
strides and inference flags. The aggregate SHA-256 hashes were

* `177b17b78bdae446675d50ffbbdf22b0cd7914b80ce3e567e8e2cd08464a3deb`
  for ordered batch identities.
* `170b790831ad27963e20deb755bc64cefc3aa2c2b21e1ef703508db28e61ee60`
  for the ordered tensors and masks.

The largest training batch held 29.54 MiB of tensors and the largest
validation batch 38.88 MiB. The CPU audit peaked at 1.05 GiB of process
RSS across both modes. It used four Torch threads in both modes under a
four-CPU quota with four Rayon threads and one OpenBLAS thread.
Only the training measurements below assess the effect of overlap.

## End-to-end training

All runs used the same L40S, driver 580.196.07, PyTorch 2.8.0+cu128,
Transformers 5.14.1, BF16 and four Torch threads. Each process used the
pinned [network-disabled container](../docs/OCR-BENCH.md) and a fresh
private output directory. Times cover both training epochs, both validation
passes and saving the adapter. They exclude initial hashing, loading and
the prompt check. Throughput divides 10,252 training images by that wall
time. The uninstrumented run preceded serial instrumentation and prefetch.
There was one run of each configuration. The shared host allowed work
on the second GPU and background file reads during the comparison.

| Input path | Seconds | Images/s | Wait for input, s | Encoder work, s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uninstrumented | 303.42 | 33.79 | — | — | 10,532 / 23,276 |
| Serial | 306.17 | 33.48 | 41.43 | 41.39 | 10,532 / 23,276 |
| Prefetch | 273.00 | 37.55 | 0.23 | 44.98 | 10,532 / 23,276 |

Input waits accounted for 13.53% of serial wall time.
The prefetch path uses one additional worker with one pending batch.
Encoding and training overlap, so the encoder time cannot be added to
wall time. The worker spent 44.98 seconds encoding and left 0.23 seconds
of input wait on the main thread. The remaining work still dominated
training time.

Compared with the serial instrumented control, the prefetch run took
33.16 seconds less (10.83%), increasing throughput 12.15%. Compared with
the ordinary trainer, the saving was 30.41 seconds (10.02%). These are
single-run differences calculated before rounding. Peak process RSS was
2,664 MiB in both instrumented runs to the nearest MiB. The high-water
marks cannot resolve the cost of individual buffers.

## Training identity

All three runs matched at the 52 logged training-loss checkpoints and
on both complete epoch reports. The trainer supervised 91,525 target
tokens per epoch, including 512 paper targets. The training and validation
batch-order digests from both instrumented runs matched the CPU audit.

The same 144 FP32 tensors were present in all three adapters with the
same shapes and exact bytes. The serial file differed in the order of
two metadata keys. Its parsed metadata and tensor offsets matched.
The following SHA-256 values describe the private artifacts.

| Artifact | SHA-256 |
| --- | --- |
| Ordinary and prefetched files | `18bdc0510e7b396de5b7bc44a02653081ba10a817f4c41204faa8a031fdf0c0e` |
| Serial instrumented file | `4511939c1f04db3c3a855303f3c925985d2b71acd70308e9da37e33c85f4340e` |
| Bytes after the Safetensors header, all three files | `df69477e74ff551e3b4b29c67d4e2a77e8aecc2c166a5c38e572ad3b09ee51ff` |

No weights, manifests, images or model outputs are included here. No
serving endpoint, Gateway routing or Document Reader behavior changed.

## Locating the difference on the full fields split

[Update replay](../finetune/ocr_adapter/replay_step.py) at `9ca5c2e`
recomputed the first 1,936 updates on each input path. All 19 intermediate
checks matched, including parameters, AdamW moments, optimizer steps
and cumulative losses. Each process saved its last state in memory.
Restoring that state and the two Torch RNGs before each attempt, we
executed the same four-image update in serial, prefetch, prefetch and
serial order.

All eight attempts had the same input tensors, labels, logits, forward
loss, epoch NLL and first validation batch. The first measured differences
were the gradients **before** clipping. They produced four different
optimizer states and four validation losses (0.69551 to 0.69779). Results
varied even within a single input mode. CPU prefetch alone cannot
explain the divergence.

[Retained-graph diagnostic](../finetune/ocr_adapter/repeat_backward.py)
then differentiated the same forward calculation repeatedly. This quick
probe used only the penultimate update for warm-up and therefore had a
different optimizer state. Each comparison kept the four-input tail,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, and dropout-free attention. At
`a9a570b` default Torch produced five and six distinct gradient digests
in separate series of eight backward passes. The final language attention
block gave identical query, key and value gradients when isolated.

At `ea07a6c` we isolated language block 7 (zero based), the last block
with an affected query adapter in that first probe. The attention operation
received identical BF16 query, key and value tensors with shape
4 × 16 × 386 × 128 and a fixed upstream gradient within each test.

| Torch policy | Distinct full gradient sets / 8 | Distinct isolated sets / 24 | Forward loss |
| --- | ---: | ---: | ---: |
| Default | 3 | 3 | 0.256810 |
| Deterministic | 1 | 1 | 0.256810 |
| Math text attention | 1 | 1 | 0.259856 |
| Default again | 6 | 2 | 0.256810 |

The isolated default kernel was `ScaledDotProductEfficientAttentionBackward0`.
Only the query gradient varied, by at most two entries per comparison
and 7.45 × 10⁻⁹ in absolute value. This reproduces variability without
another forward pass, input worker or optimizer update. It does not
establish that this operation is the sole variable in longer training.
The math implementation changed the forward loss and is a different
numerical control.

## Did the training differences change OCR?

**Strict serial and strict prefetch produced byte-identical prediction
files on all five development sets.** With default Torch, 79 of 1,316
raw readings changed between the two trained adapters. All 79 still
differed after trimming and normalization. Generated token counts changed
on 51 lines, including one additional BN line with identical text, for
80 observable differences. Cap status never changed. There were five
gains and three losses in exact positive readings. The other 71 changed
answers were wrong both times.

The [frozen comparison](../finetune/ocr_adapter/DEFAULT35.md) at
`ffa5f80` used the four full fields adapters above. Each run merged
the FP32 adapter update into a fresh BF16 printed base, then used greedy
`OCR:` decoding on the same L40S with batch eight and a 256-token limit.
Strictness applied during training only.
The table counts uncapped, normalized whole-line matches. The two strict
runs share a column.

| Development input | Lines | Default serial | Default prefetch | Strict, either | Changed raw, default pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Verified BN handwriting | 499 | 153 | 153 | 149 | 49 |
| BPS composites | 401 | 162 | 163 | 162 | 29 |
| Printed lines | 128 | 105 | 106 | 106 | 1 |
| Visible matched fields | 144 | 132 | 132 | 132 | 0 |
| Blank matched fields | 48 | 41 | 41 | 41 | 0 |
| Blank paper | 96 | 96 | 96 | 96 | 0 |

For default serial, default prefetch and strict, exact readings on the
1,172 nonblank inputs totaled 552, 554 and 549 respectively. Literal
matches before normalization totaled 550, 552 and 547. BN had 1,902,
1,891 and 1,913 edits per 11,850 reference graphemes. BPS had 717, 715
and 734 per 6,591. The default prefetch minus serial BPS change was
−0.030 percentage points. The descriptive 95%
interval from 2,000 paired resamples of 41 whole sheets was −0.171 to
+0.104 points. This interval covers variation across sheets only.

### Digit and blank checks

The readers preserved the ordered values on 453, 457 and 456 of 609
digit-bearing lines. Requiring the original script gave 451, 456 and 455.
These checks ignore other characters. The default pair differed in digit
strings on 16 lines, one script-only. Of the 15 value changes, four fixed
a reading, ten changed one wrong sequence to another, and one changed
invented digits on a digit-free BN line. Across all 563 positive lines
without reference digits, the runs invented digits on four, four and
three respectively.

An additional check found that all runs preserved the complete sequence
on only 29 of 48 leading-zero cases (15/30 BPS and 14/18 field views).
No response dropped *only* the first zero. That narrow diagnostic misses
other errors involving the first digit.

Each run returned only EOS on all 96 paper controls. On matched fields,
48/48 normal, 45/48 faint and 39/48 small readings were exact, with one
small omission. Seven blank fields elicited text, five including digits,
one of those hitting the cap. Only 34/48 groups passed all four views.
Each group shares a background across views and a target across the
three visible readings.

### Attribution and independent audit

Comparing default to strict at fixed input mode changed 222 raw readings
in serial and 208 with prefetch. Serial gained nine correct readings and
lost twelve. Prefetch gained six and lost eleven. One changed blank
answer remained a false read in both comparisons. Ordered digit values
changed on 43 and 40 inputs respectively, including inventions on
digit-free lines. The two crossed comparisons repeat these results
because the strict predictions match.

There was only one training run per setting. We cannot attribute an
individual change to CPU lookahead or to a specific backward kernel.
Equal decoded output also leaves token IDs, logits and merged weight
bytes unverified. Retain strict prefetch for reproducibility on this
setup. Of the 499 BN lines, 54 share normalized wording with the full
training set. These reused development probes cannot select a better
checkpoint or justify release.

CPU replay reproduced the private aggregate SHA-256
`f34e6dd8e0e9a513aad78835dd45b3ce3cab56a6d53c327df84f575b904b5369`.
All seven scorer tests passed. An independent recount checked the four
training reports, two strict receipts, archived `5237448` sources, device
and adapter pins, and all 60 inference files covering 664 measured
batches and 5,264 image visits. Paired events, exact outcomes, grapheme
edits and sheet intervals agreed. This local audit relied on the recorded
adapter hashes and the earlier weight checks. It did not rehash the
GPU-side weights or authenticate the originating host.
