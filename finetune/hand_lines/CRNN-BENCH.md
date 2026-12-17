# Fixed FP32 handwriting inference · 70

Can two transfer slots or CUDA graph replay speed up the [original
handwriting observer](emit_variation.py) while preserving **every FP32
byte**? This is an offline development benchmark. Use only the original
[61](WRITER-VARIATION.md) `original-1217` state and [47](DATA.md) blind
training arrays, with their existing attribution. It reads no transcripts
or text map, writes no logits and changes no model or service.

## Fixed workload and checks

[bench_crnn.py](bench_crnn.py) calls the frozen observer's lock verification,
array loader and strict FP32 model restore on its one approved L40S. Preserve
the original transform, logical reader in evaluation mode, FP32 inference,
TF32 disabled, cuDNN benchmarking off, width order, margins and all frames.
Each pass has 702 lines in 24 batches. Use one host Torch thread.

| Width | Rows | Full batches of 32 | Tail | Frames |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 242 | 7 | 18 | 128 |
| 768 | 394 | 12 | 10 | 192 |
| 1,024 | 66 | 2 | 2 | 256 |

Before the benchmark, independently verify the original model and observer
receipts on the workstation. Pin a small JSON object with exactly these keys.
All SHA-256 values are lowercase hex.

| Key | Value |
| --- | --- |
| `version` | `crnn70-v1` |
| `lock` | `6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d` |
| `tag` | `original-1217` |
| `weights` | `2b9ce166431951e5a7bc9ecd5ca37b4d032d8cf03451190fd7b03c7a5804e982` |
| `inputs` | `89d866af697ed8c7fab4355cee201bc3d50b1c4d8191fe2b086049f9790233d0` |
| `summary` | SHA-256 of the original observation's summary file |
| `logits` | Object keyed by `"512"`, `"768"`, `"1024"` with the SHA-256 of each raw C-order, little-endian FP32 array excluding its NPY header |
| `paths` | SHA-256 of the original `paths.jsonl` bytes |
| `predictions` | SHA-256 of the original `predictions.jsonl` bytes |

Keep the gold digest external to the file. Only the digest of the original
summary travels with the benchmark. Establish its link to the archived
arrays, path files and lock independently before launch.

After every warmup pass, measured pass and recovery pass, check shape,
finiteness and all three raw array digests. Recreate every argmax on CPU,
use the original row encoder for the logical collapse, count malformed
markers and verify both canonical JSON streams against their hashes.
A single changed bit fails the run, even with identical predictions.
The final output directory is created only after the checks succeed and
contains `summary.json` alone.

## Paired wall time

In each phase run one full checked warmup per arm, then eight paired rounds
in AB, BA order repeated four times. Keep every observation. Time one
complete pass from the shared pageable input arrays through the final CPU
copy into shared pageable FP32 output arrays, including queue fill, drain
and device synchronization. Prepare and clear buffers before starting.
Poison pageable, pinned and captured outputs with NaNs outside the timer.
Measure validation separately. Loading, buffer setup and graph construction
each have their own timers. Argmax, path serialization, validation, storage
and process startup are outside inference timing.

1. **Eager then asynchronous.** Eager uses blocking pageable transfers
   and synchronizes each batch. The alternative alternates two slots.
   Copy pageable input to pinned memory, upload into persistent device
   storage, run the same transform and model, download to pinned memory,
   then copy to the same final pageable destination. Separate streams
   exchange events in upload, compute and download order. Each slot
   retains its output tensor through download completion. Wait for
   completion and copy to the destination before reusing the slot.
2. **Asynchronous then graph.** Compare the same asynchronous path against
   graph replay of only the transform and model on the compute stream.
   Nine checked asynchronous passes in phase one have already warmed
   each distinct (width, count, slot) on the same compute stream.
   Nine graphs share the two persistent input slots. Retain
   their outputs. Each graph pass requires exactly 24 replays, with
   no padding, recapture or eager substitutions. The first full checked
   graph pass occurs after capture.

An explicit unsupported-capture error can produce only a phase-one result.
The runner must leave capture mode, synchronize successfully, release
captures and pass fresh eager and asynchronous checks. Ambiguous failures,
replay errors, out-of-memory errors, poisoned streams or failed recovery
abort the run. Do not reuse a failed CUDA process.

Report each round's A/B wall-time ratio, its median and full range, and
702 divided by the median wall time for each arm. Use within-phase pairs
only. The graph pools exist throughout the second phase, including its
asynchronous control. No result establishes live service latency.

## Memory and execution

Each pass uploads 23,715,840 bytes and downloads 81,523,200 bytes. Those
are also the shared pageable input and output tensor sizes. The two pinned
slot pairs request 3,145,728 input bytes plus 10,813,440 output bytes
combined. Both exist in every arm. Their device input storage requests
3,145,728 bytes. Successful graphs retain 27,456,000 bytes of logical FP32
outputs plus graph workspaces. Tensor payloads omit allocator rounding,
driver staging, CUDA context and framework overhead. Record process RSS
high water in bytes, cumulative across phases. For setup, capture and
passes use absolute GPU allocator values and peaks, including surviving
pools and caches. Pass peaks reset after poisoning and synchronization.

Run the CPU tests with CUDA hidden. For the hardware benchmark use the
[approved offline procedure](../../docs/MODEL-OPERATIONS.md) and the same
image and single device as 61. Keep code, model, blind directory and pins
read-only. Use a fresh private destination outside Git.

```sh
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest test_bench_crnn test_emit_variation
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B bench_crnn.py --checkpoint /model --blind /blind --lock /pins/models.lock \
  --pin 6a51fee5c53de60652891ca108d68a5d7f2ce1141f50c047fc285262a174216d \
  --tag original-1217 --gold /pins/gold.json --gold-pin "$GOLD_SHA" --out /out/run
```

The tests use invented CPU tensors and deferred copies through weak
references. They exercise missing writes, stale graph outputs, altered
bytes, partial capture and failed recovery. Actual graph support, transfer
overlap and speed require the separate hardware experiment.
