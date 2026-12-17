# Replaying receipt reader verification

Work locally with a private lab root outside Git. Use a locked CPU
environment for the small models, with no visible CUDA device and one
thread each for OpenMP, MKL and OpenBLAS. Preserve the [training
method](ROLE71-METHOD.md) and [independent panel](ROLE71-EVAL.md).
Only the 384 sorted, label-free page records go to the isolated host.
No scan, credential, reference, trainer or authored generator belongs
on the GPU host.

The [runner](role71_run.py) uses the same detailed instructions and
schema for both Gemma checkpoints. Run its check mode with each
local tokenizer in the image and require identical receipts before
creating the inference lock. Score both checkpoints offline under
the [two-card launcher](role71_lab.sh) on devices reserved by UUID.
Each process verifies the local checkpoint, warms up once and records
96 batches. Replay mode verifies the original input and output token
paths using the CPU and the pinned tokenizer. Do not regenerate a
completed run to repair an interrupted file transfer. Recover it with
a fresh host checksum manifest and verify the original times.

## Existing receipts

The locked procedure records hashes of the private transfer wrappers
as well as the public runtime. The workstation [verifier](role71_study.py)
checks every recipe and runtime pin, actual model files, input records,
blind token paths, answer files, elapsed times and device samples.
The answer lock binds the results before opening any reference record.
The [scorer](role71_score.py) also requires an exact second replay of all
small-reader probabilities, lines and abstentions.

Both exchanges change the correct literal. Exchanging the labels also
moves the correct line, while exchanging values leaves the correct line
in place. The six remaining edits move between a unique answer and an
obligatory abstention in either direction. A response with the right
direction can still point at a wrong line. Require exact typed evidence
on both states. Report the total change in false claims, newly introduced
claims and removed claims so a gain in one field cannot conceal a loss in
another.
