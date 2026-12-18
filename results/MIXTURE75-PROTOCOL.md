# Can buffer reuse and operand ordering reduce the cost of combining handwriting readers?

Freeze the 702 internal emissions, Python winners, all rank bits,
prior, compiler and search algorithm from the [bounded decoder
study](ENSEMBLE68.md). Compare only the [probability conversion](../finetune/hand_lines/MIXTURE75.md)
and associated worker coordination. Any disagreement in the FP64
mixture, any of the 16 ranks or winning sequences invalidates the timing
claim. Never reorder the three readers. Swapping operands within each
pairwise log addition is the candidate change.

The [workstation harness](../eval/mixture75_timing.py) runs on logical
CPUs 4–7 of the same shared workstation. First compare FP32 triples
through winning raw ID lists. Keep the same search, prior, batch tails
and checks. The primary result is median paired speedup across 12 rounds
on four threads. Require a ratio above one and at least nine faster
rounds, with no differences. Repeat with one worker as a secondary check.
Then measure conversion alone, retaining the whole FP64 mixture. For
four workers, the original serial converter runs on matching shards with
an output copy per shard. That secondary comparison includes this copy
and is not an isolated estimate of arithmetic cost.

In each phase first warm up once per method and worker count. Repeat
the balanced four-order schedule three times. Verify every result outside
the timer. Check raw inputs and packed prior afterward. Report setup,
paired ratios, median times and throughput separately. Avoid summing
speedups or claiming end-to-end service improvements.
