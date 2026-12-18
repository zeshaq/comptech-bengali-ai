# Do two independent CUDA streams help on the same L40S?

The [single-stream experiment](TRIPLE77.md) found a remaining median
475 ms of waiting for ready batches even with CPU decoding overlapped.
Keep that full pipeline and the original three Both readers. Compare
one CUDA stream to alternating successive batches between two streams
on the same GPU. Test only the fixed 702 raster inputs and CPU priors
of that study, preserving its complete verification. No new examples,
weights, decoding settings, service or device beyond one reserved L40S.

## Fixed comparison

Use one process with the same CPU, Torch and precision settings as
study 77. Keep the three models in evaluation mode. Keep both
sets of GPU buffers and all twelve graphs resident in both timing
arms. Reuse the same per-job pinned copies and events in every pass.
Each of 24 blocks is submitted once with unaltered dimensions and
ordering. A single submitting thread enters a stream context for
every block in both arms, making the host dispatch work comparable.

1. Allocate exact static inputs and graph outputs separately for
   each stream. Share only immutable model data. Each stream orders
   its own host-to-device copy, three consecutive readers, stack
   and device-to-host copy before the event of that job. A later
   job on the other stream cannot overwrite these allocations.
2. Fill every buffer with sentinels and synchronize before each
   pass. First do a separate verified eager pass on each stream
   and capture six exact shapes independently on each. Stop on
   any CUDA error or numerical mismatch. Record all preparation,
   clearing, checking, memory and capture costs.
3. In the control put every job on stream zero. In the treatment
   alternate streams by zero-based job index modulo two, starting
   on stream zero. Submit all work before consuming results. In
   both arms wait in original order on each corresponding event,
   decode with four CPU threads, and finally drain both streams.
   A later job can finish first but cannot be consumed first.
4. Warm each path once. Measure twelve pairs, alternating order,
   control first in odd-numbered pairs. Time from plain host
   rasters through completion of raw CPU paths as in study 77.
   Verify all FP32 bytes, winning marker IDs and logical IDs after
   every pass. Report per-pass times, order effects, peak allocation
   and reservation, minimum sampled free memory, and overhead to
   retain a second set of buffers and graphs. The measured control
   has both sets resident. Compare memory separately to study 77.

Retain the one-stream path unless there are zero differences on
all 28 passes, median paired speedup at least 1.05×, at least nine
wins, favorable medians in both orders and at least 32 GiB free at
each sampled point. Report leave-one-out medians. Timings on this
shared laboratory host cannot establish service latency or actual
hardware stream overlap.
