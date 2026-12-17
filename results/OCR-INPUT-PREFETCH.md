# OCR adapter input timing · 17 December 2026

**One batch of CPU lookahead reduced wall time from 303.42 to 273.00
seconds** against the uninstrumented trainer. Training throughput rose
11.14%. Both runs produced the same adapter file byte for byte. Keep
prefetch optional until it has also been checked on the current split.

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
