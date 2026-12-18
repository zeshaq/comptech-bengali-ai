# Printed words with measured positions

This lab experiment asks whether a small trainable model can read a
clean printed Bangla and English line and return each word at its own
ink location. It starts with random parameters and [invented training
material](TRAINING.md). No OCR checkpoint, teacher predictions, application
traffic or handwriting is used. No licence, release, product support
or approval is inferred from training a new model.

## First experiment

* Use the full `printed-words-1` corpus, seed 1217, six gap-classification
  epochs at batch 512 and twenty recognition epochs at batch 192. Use a
  single isolated L40S, the pinned offline PyTorch 2.8.0 lab image and
  the final checkpoint. Run the 288-image smoke stage first for execution
  checks only. Discard its weights. Do not use the independent
  [printed evidence test](../../results/PRINTED-EVIDENCE.md) to choose
  model size, settings, boundaries or checkpoint.
* Keep original pixel coordinates throughout. Detect visible dark ink
  in a grayscale horizontal line. Present each internal gap to a small
  classifier with a local ink window and gap width divided by line
  height. During training use the renderer’s exact word rectangles to
  mark between-word gaps. During inference the model splits at logit
  zero. Enclose the ink on each side using half-open pixel rectangles.
  An image with no detected ink yields an empty word list.
* Train a convolutional and bidirectional LSTM recognizer using
  connectionist temporal classification (CTC) on individual training
  words with reference gaps. A word has up to 64 frames, one per four
  pixels on its resized canvas. The label is a sequence of Unicode code
  points from the 145 non-space symbols. Keep both sets of digits. Use
  no dictionary, language postprocessor or automatic numeric conversion.
  Development accuracy during training assumes correct word separation.
  Measure the entire line pipeline separately on anonymous inputs.
* At inference collapse adjacent repeated frame IDs, then remove blanks.
  Calculate the CTC probability of that exact greedy sequence by summing
  over its possible frame alignments. The reported word probability is
  conditional on the detected crop. It does not measure localization or
  guarantee correctness. An empty CTC result on a detected word is still
  a detection and can be a transcription error.

The current model relies on dark text and gaps visible in a horizontal
projection. Touching words cannot be separated by that rule. The model
cannot identify pages, rotated regions, table cells or handwriting. It
does not provide a line-level quality estimate or server usage. Its
private scoring output is outside Reader’s live contract.

## Offline training

Mount only the reviewed scripts and stage read-only. Use an empty
private output directory's parent for the writable mount. The training
entry point creates its own destination. The runtime needs NumPy, Pillow,
PyTorch and Safetensors. Use the per-device reservation checks in the
[GPU guide](../../docs/OCR-BENCH.md).

```sh
python3 -B train_scratch.py --root /data --out /out/run \
  --expected 3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a \
  --epochs 20 --boundary-epochs 6 --batch 192 --lr 0.0015
```

The trainer checks all manifest and image digests and writes the
configuration, final state in Safetensors and a separate training report.
Record timing, peak allocations and the exact artifact hash. Floating
point training can vary between runs. Keep all images, labels, predictions
and weights outside version control.

## Additional Bengali examples

The second comparison uses **60,000 extra word occurrences per epoch**
on top of the original 75,776 and keeps the same 2,176 development lines.
The control repeats original Bengali-letter occurrences without numerals.
Shuffle all eligible indices with the fixed `word-replay-1217` seed, cycling
only after a full pass. The training arm adds 60,000 distinct invented
Bengali sequences with broader conjunct, vowel and typeface coverage.
Check their spelling cores against the original training and development
vocabularies. Neither arm modifies gap training. Check its final state
independently. Use 20 epochs, 708 updates per epoch, batch 192 including
the last short batch, identical initialization and the original learning
rate settings. The endpoint is the final state. Compare joint words,
positive lines, conjuncts, digit script and value errors, blanks and
confidence errors. This comparison changes the distribution of spellings
and styles together. Report training time separately.

For the longer control add `--extension replay`. For the training arm add
`--extension syllables --added /extra "$SUPPLEMENT_SHA"`, using only the
reviewed synthetic training directory. Both use the [same training
command](#offline-training) otherwise. Keep held-out labels and application
data out of both processes.
