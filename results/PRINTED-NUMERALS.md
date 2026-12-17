# Mixed digit scripts in the printed word reader

## Fixed comparison · 17 December 2026

Can targeted practice with script switches improve reading a number
containing both Bengali and ASCII digits, without damaging ordinary
words or numbers written in a single script? This is an offline
experiment using only newly invented printed examples and the original
[synthetic training history](PRINTED-SCRATCH.md). Keep the independent
test outside training, calibration and model selection.

### Training

The reference is the syllable-trained model
`ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2`.
Start each continuation at that same checkpoint. Freeze the entire
boundary classifier, including its running buffers. Use the original
recognizer, greedy CTC decoding and ink observations throughout.
The [training panels](../finetune/printed_words/NUMERAL-TRAIN.md)
change the scripts while holding the underlying numbers, punctuation,
fonts and counts fixed. The replay control instead revisits older
digit-bearing crops.

Every continuation sees 24,576 lexical examples from the original
training set, 24,576 from the syllable supplement and 24,576 from its
assigned numeric panel. Each subsample is fixed without replacement.
The [CPU builder](../finetune/printed_words/numeral_batches.py) checks
the complementary script pairs and entire prior numeric exclusion list.
The [trainer](../finetune/printed_words/train_numerals.py) reads the
sealed inputs, verifies the parent and uses the existing recognizer
optimizer, augmentation and loss. Run six epochs of 384 updates with
batch 192, AdamW, peak learning rate 0.00015 and the existing warmup
and cosine schedule. Use BF16 convolutional training, FP32 recurrent
layers and CTC loss. Report only the final epoch. Development monitoring
uses known word boundaries and never determines when to stop.

| Seed | First | Second | Third |
| --- | --- | --- | --- |
| 1217 | Replay | Homogeneous | Mixed |
| 1218 | Homogeneous | Mixed | Replay |
| 1219 | Mixed | Replay | Homogeneous |

### Blind reading

Use a fresh process for each model and split on one reserved L40S.
Freeze the ten checkpoint digests before staging any independent
evaluation images. Use the [blind predictor](../finetune/printed_words/read_scratch.py)
at batch 32 and the original image order. Keep labels and individual
outputs private. Check unchanged word boxes across the ten runs on each
input. Strict Torch determinism is not claimed for CTC training.

* Primary outcome is the count of **exact, located mixed numbers**
  in [2,048 single-flip images](../finetune/printed_words/NUMERAL-EVAL.md),
  mixed minus homogeneous training, averaged across matched seeds.
  Require exactly one predicted box, IoU ≥ 0.5 and exact NFC text
  including punctuation and digit script. Count splits, omissions and
  misplaced boxes as failures.
* Show the same outcome for the other 2,048 single-script images.
  Keep exact digit strings and ordered decimal values separate, retaining
  leading zeros. For controlled edits report both endpoints correct
  on the entire word, and whether both edited digit slots match in
  readings of the correct digit length. Report false readings among
  single positioned answers with raw sequence probability ≥0.99.
  That probability excludes segmentation uncertainty.
* Show paired gains and losses by seed. Use 2,000 paired resamples of
  whole groups with seed 1217. Keep the eight observations together
  and average seeds within group. The interval describes the rendered
  groups conditional on these runs. It does not measure variation over
  future training seeds. Include ordinary [development](../eval/printed_development.py)
  results on all 4,736 words, 2,048 nonblank lines and 128 blanks.

### Replay

Use the isolated software and [device checks](../docs/OCR-BENCH.md).
Archive the printed-word Python files from `f0e62e3` under `/code`.
Keep data and the checkpoint read-only and use a new owner-only output
folder each time. Prepare once without GPU access. For training mount
only the sealed panel and parent in addition to software. Use the
verified SHA-256 of the CPU receipt as `PANEL`.

```sh
python -B /code/train_numerals.py prepare --full /full --syllables /syllables \
  --numerals /numerals --out /out/run \
  --pin f9c0b4196be0586c834fb901df287904c783d2523c64ab33b17c751092574cc0
python -B /code/train_numerals.py fit --parent /parent --panel /panel \
  --out /out/run --arm "$ARM" --seed "$SEED" --pin "$PANEL"
python -B /code/read_scratch.py --model /model --model-sha256 "$CHECKPOINT" \
  --input /input --input-sha256 "$INPUT" --out /out/run --batch 32 --tag "$TAG"
```
