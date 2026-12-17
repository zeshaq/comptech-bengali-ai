# Can whole-line spacing prevent false word splits?

## Frozen comparison · 17 December 2026

The [earlier blind comparison](PRINTED-BOUNDARIES.md) found substantially
more correctly read words but fewer complete lines after teaching the gap
classifier to recognize short spaces. Keep that blind set closed. This
study measures the effects of using nearby gaps and line-level statistics
on a [new set of invented lines](../finetune/printed_words/SPACING.md).
Every decision uses visible geometry and learned features. There is no
dictionary, script conversion, transcript correction or reference-text
input at inference.

**Primary comparison** is the change in complete positive lines for
context versus local. Require every word in order, with literal text
and one-to-one, text-blind bounding-box IoU of at least 0.5. Extras
invalidate the line. Also report precision and recall over every word,
empty and nonempty blanks, excess cuts, digit sequence accuracy, missing
zeroes, losses on ordinary spacing, whole lines at each length and warm
time. Compare every arm, including the original, on the same images.
Use [the previous paired estimator](../eval/boundary_trial.py) with 2,000
draws of complete source groups. Interpret intervals descriptively.
No operating point or service decision will be selected on test.

## Arms

1. **Parent** uses the original syllable-27 gap classifier.
2. **Narrow** uses its continuation on original and shortened spaces.
3. [**Relative**](../finetune/printed_words/relative_spacing.py) keeps
   all parent cuts. A new proposal from narrow must overcome the costs
   of an unusually small gap, short fragments and adjacent competing
   boundaries. A nearby wide parent cut prevents an additional split.
   This heuristic was developed on the earlier **development** data.
4. **Local** learns a new decision from a frozen narrow encoder, its
   score, normalized gap and neighboring ink run widths and edge flags.
   The same token is repeated in all five slots of each update.
5. [**Context**](../finetune/printed_words/line_context.py) substitutes
   the nearest token on each side, the line mean and a channel-wise
   maximum for four of those slots. Preserve a zero threshold. Keep
   padding out of every reduction and reassemble complete sequences
   even across 1,024-gap encoder chunks.

The last two arms have 157,249 allocated parameters each, matching
initial values, feature bytes and training order. Their effective
capacity differs. In local, the first five weight blocks in each
residual update act on the same vector and can be summed. The comparison
tests the complete implementation. It cannot isolate a context effect
at equal effective capacity. All five use robust foreground and the
same frozen CTC word reader, with the [one-batch lookahead](../finetune/printed_words/LINE-PIPELINE.md).

## Training

The [view builder](../finetune/printed_words/line_training_data.py)
at `c9d0cce` used only the original 33,792 training images. For each of
12,288 multiword lines use the original view, an earlier shortened view,
a moderate shortening and a within-line mixture of short and long gaps.
Clipping to the original width and rounding can leave gaps unchanged.
For other lines present one view if there is a cut candidate. Omit
zero-candidate lines from optimization. This changes the exposure
of multiword lines relative to previous training.

Every epoch used 63,370 line views, 1,072,137 gap presentations and
172,032 positive boundaries. Of the 43,008 true spaces, 43,000,
41,894 and 37,612 changed widths in the three altered views. No other
width changed. Neighboring changes still altered the masks for 63,360,
55,810 and 50,011 within-word positions. An independent reconstruction
counted 62,304 distinct mask-and-geometry sequences. Each alteration
affects classifier views only. The first two arrays reproduced the
previously verified training pair. All four matched between two CPU
environments.

The [trainer](../finetune/printed_words/train_context.py) at `4e3abe6`
ran 14 epochs of AdamW, unweighted binary cross entropy, batch 256,
seed 1217, 3,472 updates, peak learning rate 0.002. Both ran with
deterministic Torch settings. All 2,159,733 padding positions per
epoch were excluded. The final batch had 138 sequences. Both frozen
networks remained unchanged. The local and context arms took 22.16
and 28.81 seconds for optimization and an additional 2.44 and 2.45
seconds for frozen visual features. Both peaked at 2,428 MiB allocated
and 2,718 MiB reserved on one L40S.

Training used the original foreground, while all inference arms use the
new robust estimator. On the original nonblank training set this changed
7,204 masks, 1,679 extents and 261 gap counts. Robust foreground also
activated on 182 of 1,024 original training blanks. Those 182 produced
a single region with no candidate gap, so none of the five cut methods
can suppress it. Report blank performance on each corpus separately.

## Evidence and order

| Artifact | SHA-256 |
| --- | --- |
| Lab training input receipt | `98de356ec342a8aef1f7c6cfbd9fd19fd205d2ad50495294a78f17b62af264d5` |
| Permutations | `bb2e3160bc9971b998100bd19a695e486d8daa2fccdad0891a0f080df6a9d9b6` |
| Local weights | `475957a038be60762781b6103d7b355d235708297733c0e4cf0422aeaf502158` |
| Context weights | `52ce39ea044b279b943a8b82ddd8c512585ffdbe95e8658acfceec99d51bc3ee` |
| New split manifest summary | `d341b7fd6e9c7699187aa76cf3c8fc744cb4ba5269edf290e4906989c6c9c509` |

Use the same single reserved L40S, read-only sources and input mounts,
no network and fresh lab destinations. [Observe](../finetune/printed_words/observe_spacing.py)
at `4c953d3` in the order shown above. Parent and narrow must reproduce
all earlier development observations byte for byte. Collect **fit**
and seal the five run summaries. Verify the [CPU comparison](../eval/spacing_trial.py)
including recomputed foreground and relative decisions. Fit separate
[confidence estimates](SPACING-CONFIDENCE.md) and freeze their digest
before observing **test**. Use those fixed classifiers and estimators
with no tuning on either new split.
