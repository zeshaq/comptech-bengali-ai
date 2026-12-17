# Printed line reader trained from scratch

**4,480 of 4,736 development words were correctly read and located.**
The first complete run used only 3,046,915 trainable parameters and
no earlier model weights. It preserved 263 of 263 standalone leading-zero
strings, but it still confused the ASCII 8 and Bengali ৪. This is a
controlled trial on invented horizontal lines. It cannot establish
accuracy on scanned documents.

## First model · 17 December 2026

The [recipe](../finetune/printed_words/README.md) at `3d5105d` fixed
the final checkpoint, using the [renderer](../finetune/printed_words/TRAINING.md)
at `783d2ab` and [training script](../finetune/printed_words/train_scratch.py)
at `6d62e09`. A small execution check yielded empty strings after just
12 recognition updates. We discarded those weights and trained from
scratch on 33,792 synthetic images. No image, word or complete nonblank
label repeated between the training and development splits. All training
and development input and nonblank full-line hashes were disjoint from
the [separate printed evidence study](PRINTED-EVIDENCE.md).

The model trained on 75,776 word images, 43,008 interword gaps and
266,739 gaps inside words. It used FP32 parameters, BF16 convolutional
training and FP32 recurrent layers on a single L40S. Staging took
27.05 seconds. Training with development checks took 201.19 seconds.
Total time through saving the model was 228.28 seconds, with 2,905 MiB
allocated and 3,214 MiB reserved at peak. The private final model SHA-256
is `9055e70e64db3720c013006ee98451672b8f723304f66f24c6a051b3186e4479`.

On development crops with reference word boundaries the final model
read 4,487 of 4,736 correctly. In a separate run on line images alone
the gap classifier missed four of 2,688 word breaks and inserted no
extra breaks. The [blind predictor](../finetune/printed_words/read_scratch.py)
used no labels or reference rectangles. It enclosed visible dark ink in
original coordinates. The [scorer](../eval/printed_development.py)
paired detections to references one to one by geometry, requiring
intersection over union of at least 0.5. A joint match also requires
the exact NFC word and original script. A line needs every word in
order, no extras and no omissions. NFC changed no prediction.

| Group | Entire positive lines | Correctly located and read words | Missing | Extra |
| --- | ---: | ---: | ---: | ---: |
| All | 1,810 / 2,048 | 4,480 / 4,736 | 6 | 2 |
| Single word | 1,200 / 1,280 | 1,200 / 1,280 | 0 | 0 |
| Two to seven words | 610 / 768 | 3,280 / 3,456 | 6 | 2 |
| Bengali script only | 949 / 1,110 | 1,843 / 2,018 | 1 | 0 |
| Latin or ASCII digits only | 559 / 569 | 1,013 / 1,024 | 2 | 1 |
| Both scripts | 302 / 369 | 1,624 / 1,694 | 3 | 1 |

All 128 blanks correctly yielded no regions. Of 4,730 matched words,
250 were misread, with 313 grapheme edits on 24,695 matched reference
clusters. Of 806 words containing conjuncts, only 603 were correct.
All 1,086 Bengali numeral words were correct. Of 802 ASCII numeric
words, 789 were correct. Ten errors changed 8 to ৪ on isolated eights
or percentages and the other three references were lost or merged.
Currency and punctuation are part of each reference word.

The word score is the CTC model probability of its own greedy reading,
conditional on the proposed region. At 0.99 or higher, 42 of 4,280
matched words were still wrong. Thirty-eight of those errors involved
conjuncts. The Brier score on matched words was 0.03564 and the
eight-bin expected calibration error was 0.03045. Extras and missing
words are charged to joint precision and recall separately. These
scores neither establish line confidence nor set a review threshold.

The first prediction job wrote all readings then failed to record a
script hash. The fix at `1337e86` added a complete reporting test. A
fresh run produced identical prediction bytes and all 2,176 records
passed verification. The batch-32 run took 2.045 warm seconds. No
Reader traffic, customer documents, service or grants were involved.

## Batch experiment

Use the same first checkpoint and identical ordered development inputs.
Run batch sizes 1, 8, 32 and 128 in that order, then in reverse, each
in a fresh process on the same idle GPU. Use batch one as the reference.
Include input reads, hashes, preprocessing, both networks, CTC scoring
and decoding. Exclude startup, loading, warm-up and file writing. Report
line throughput, batch p50 and p95 latency, allocator peaks, changed
boxes, raw strings, score differences and crossings at 0.90 and 0.99.
Record changes even if they do not affect the overall accuracy.
These runs are separate from the first single pass above.

### Results on one L40S

Both passes produced identical prediction files at each fixed batch size.
Across sizes, every raw reading and every box stayed identical. Scores
varied for most of the 4,732 emitted words, but no score crossed 0.90 or
0.99. The [independent validator](../eval/printed_batches.py) checked
all eight runs against the frozen development inventory, model, code,
GPU identity, run order and raw prediction digests.

| Batch | Pooled lines/s | Batch median ms, forward / reverse | Batch p95 ms, forward / reverse | Peak allocated / reserved MiB | Changed scores vs batch 1 | Max absolute change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 230.25 | 4.3 / 4.3 | 5.9 / 6.0 | 90 / 234 | 0 | 0 |
| 8 | 704.30 | 9.9 / 10.1 | 22.2 / 22.5 | 136 / 630 | 4,365 | 0.00185 |
| 32 | 1,060.10 | 29.2 / 29.6 | 39.3 / 39.3 | 243 / 1,202 | 4,395 | 0.00147 |
| 128 | 1,233.33 | 101.8 / 99.0 | 160.1 / 150.4 | 434 / 794 | 4,414 | 0.00153 |

Batch 128 delivered **5.36×** the throughput of batch one. It had only
17 batches per run, so its p95 is the largest observation. Batch 32
achieved 86% of the largest batch's throughput with a shorter batch wait.
These measurements exclude queueing and page preparation. A preflight
checked for active processes and acquired the device lock. Receipts
alone cannot prove exclusive GPU use throughout each run.

## Additional Bengali recognition examples

At `e56e197` the [supplement loader](../finetune/printed_words/supplement.py)
fixed two training schedules. Both extend the original 75,776 words to
135,776, still with 20 epochs and batch 192 (14,160 recognition updates).
The control samples repeated shuffled passes over 28,584 Bengali word
occurrences. The treatment uses 60,000 [newly rendered strings](../finetune/printed_words/SYLLABLES.md)
at `403f3db`, including 46,676 with conjuncts and 12,021 with punctuation.
They combine Bengali syllables and need not be dictionary words.
No full or punctuation-stripped token duplicated a training or
development word. The image and full-line hash checks also excluded
overlap with the separate evidence study. All examples retained enough
CTC frames under the largest shrink factor.

Only recognition examples vary between these two schedules. Use the
final weights and the same batch-32 inference at `1337e86`. Compare
jointly read and located words, exact ordered lines, conjuncts, both
numeral scripts, misses, extras, blanks and confident errors. Prefer the
highest development joint word count for the subsequent independent
check, breaking ties by exact lines and then the smaller training set.
Retain the first model as a reference.
