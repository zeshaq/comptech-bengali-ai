# Does a longer character history help read handwriting?

The [earlier decoder](../../results/HAND-VARIATION.md) uses up to three
preceding characters. Test an additional causal language model on
the **same 16 paths** per line. Keep the old scores, raw paths and
unaltered top reading. This is an offline training diagnostic. No text,
weight or score in this study is a Reader correction or a release.

## Data boundary

Use only [BN-HTRd training](DATA.md) with the original attribution and
split. On the workstation, fit only from integer sequences in the pinned
length and target arrays of the 11,234 training lines. Keep the original
order within a line, all 474,874 characters and every line occurrence.
No images, vocabulary text, earlier predictions, diagnostic labels or
additional language data enter a fit. Use the final weights of three
models before opening any diagnostic observations for this comparison.
Private files, including learned models, stay outside Git.

The three frozen Both readers, seeds 1217–1219, already saw the
diagnostic pixels during evaluation. Their [emissions](WRITER-VARIATION.md)
and earlier aggregate errors informed this question. The eight held
folders supply internal development evidence only. No tuning or
further fitting on these results. No separate evaluation sets here.

## Fit three next-character models

* Each line starts with a zero embedding and zero recurrent state.
  At position i predict the current ID using only IDs before i.
  Use 64-dimensional embeddings for the 164 nonblank IDs and a fixed
  zero vector for padding and start. Use two forward LSTM layers of
  width 128, dropout 0.20 between layers, and a biased linear output
  for 164 nonblank classes. Use the default PyTorch initializations.
  No end symbol or blank target. Average cross entropy over the real
  tokens in each batch. Mask right padding completely from the loss.
* Train CPU FP32 with deterministic algorithms and four threads,
  once per seed 1217, 1218 and 1219. Use the seed for model and dropout
  and a separate CPU generator at seed + 82000 for orders. Each epoch
  group rows by ceiling of length divided by 16, shuffle within each
  nonempty group in ascending group order, split at 128, then shuffle
  the batches together. Keep every tail. Right pad to the longest
  sequence in each batch. Train 20 epochs, AdamW, weight decay 0.01,
  global gradient norm cap 1, cosine learning rate from 0.003 to
  0.0003 at the start of epoch 20. Keep all three final models.
  Verify initial states, exposure, orders, finite weights and a
  synthetic prediction after reloading. No stopping on validation.

## Candidate set and scoring

Restore the [bounded search](ENSEMBLE-SEARCH.md) and the exact
[four-gram](PRIOR80.md) for the three-model mean probability at
every frame, including padding. Keep all 16 distinct raw nonblank
paths with their FP64 scores per line. Reproduce the winning raw and
logical sequences of study 61 before reranking. An empty string has
zero extensions. Allow unexpected marker IDs in all calculations and
interpret the chosen sequence once at the end using order.logical.

Compute each next-character probability on the recorded prefix under
each new model, without dropout. Use FP32 logits, FP64 log-softmax
and the arithmetic mean of the three probabilities. Let p be the
four-gram probability and q the mean neural probability for a token.
Evaluate three fixed choices for each line.

1. **Original** uses the recorded top path.
2. **Blend** adds 0.20 times the sum of ln((p + q)/2) minus ln(p)
   over the extensions of a path to its original search score.
3. **Neural** replaces the blend probability with q in that expression.

This changes the prior term, keeping the length bonus and the original
prefix-pruned alignment mass. It cannot bring back a pruned candidate.
Break exact ties in original rank order. No normalization, spelling
correction or token insertion during selection. Freeze all rank choices
and outputs before joining references. Record rank movement, setup
and reranking cost. Reject any drift in the archived baseline.

## Paired measurement

Primary is **Blend minus Original** in grapheme error percentage points
on the 564 lines with less familiar wording. Report Neural as a
descriptive comparison to Original. Use [the original scoring](DECODE.md)
including the unseen character. Count gained and lost exact normalized
and literal readings, conjuncts, digit sequences and digit values,
and newly introduced or removed digits on lines without digits. Report
word and code point errors, the remaining 138 lines, and all 702.
Use all 8^8 equally weighted folder draws for paired 95% intervals
with the original nearest ranks, omitting zero denominators only for
the affected metric. Include folders with zero rows in a subset.
Report separately the lowest achievable normalized grapheme edit sum
and number of lines with some exact path, using the labels **only after
selection**. These describe the limits of the candidate set.

To justify testing Blend on fresh sources require a negative upper
interval bound on the primary, no net loss in normalized exact lines,
conjuncts, exact digit sequences or digit values, and no net increase
in invented digits on the primary subset. Show new losses even when
net safeguards pass. Preserve the old decoder for reproduction.
