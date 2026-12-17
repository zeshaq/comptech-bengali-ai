# Overlap a three-reader GPU pass with CPU decoding

## Decision before measuring

Use one reserved L40S to test whether removing the full-device barrier
before CPU decoding reduces time from **ordinary host rasters to raw
winning paths**. Require complete FP32 equality with all three archived
states, identical paths, and at least a 1.05× median paired speedup over
12 rounds. Require at least nine wins, with a favorable median in each
of the two execution orders. Otherwise retain serialized decoding for
this workload. Keep every ratio, even on a shared or variable host.
Report the peak reserved memory and whole-device free memory separately.
No choice of weights, decoding parameters or document acceptance follows.

* Keep the 702 anonymous [training-partition lines](PILOT.md) and the
  original 24 batches of up to 32 including all three tails. Use the
  [Both fits](../../results/HAND-VARIATION.md), seeds 1217, 1218 and
  1219, in that order. Check the original state and emission locks.
  Use FP32 inference, one Torch host thread, no autocast or TF32.
  Store only the expectation hashes in the lab benchmark control.
* Build the [bounded decoder](ensemble_search.py) with the pinned
  workstation compiler and authenticate the exact binary inside the
  offline container. Reconstruct the fixed prior using only previously
  staged integer training targets. Verify both prior and extension
  bounds against the workstation. In case of numerical incompatibility
  stop before timing and record the reason. Keep the [same probability
  conversion](mixture75.py) and four CPU threads. Measure the combined
  workload on this host without multiplying previous speedups. Check
  the final raw marker IDs before logical interpretation and separately
  check the interpreted results.
* Clear each [runner](triple77.py) buffer before use. Run one eager
  serial pass and verify all bytes and paths before capturing one graph
  per exact width and batch count. Use the same six graphs, four-thread
  CPU decoder, static buffers and pageable-to-pinned copies in both
  measured paths. Warm up each path once. Alternate full-pass order
  starting with serial then overlap, for six cycles of two pairs.
* Both paths enqueue all 24 blocks on one GPU stream. Reuse each
  transformed raster for three consecutive forwards, stack the outputs
  and copy to separate pinned CPU slices. The serial path waits for the
  entire device. The overlap path omits only this initial wait. Both
  then wait on each block's event in order and decode that block on
  CPU. Finish all CPU work and synchronize before stopping the clock.
  Record elapsed submission, initial barrier, ordered readiness waits,
  decoding and drain. These host-side spans do not measure individual
  kernel times or establish the amount of physical overlap.
* Outside timing, recheck the complete concatenated FP32 byte stream
  for each model and width, every raw winning sequence and all logical
  IDs on every run. Reject any change, missing width or tail, incomplete
  round, reordering or invalid timing. Record capture, eager and graph
  warmups, setup, memory and verification costs separately. Report
  paired ratios, order sensitivity and leave-one-out medians.
* Omit source pages, reference text, fit images, page reconstruction,
  service queues, transport and disk output from the measured operation.
  Use no public endpoint or application routing. Revert by exiting the
  process. Keep independent one-model observations and the original
  offline decoder as the reproduction path.
