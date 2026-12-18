# Can an independent number recognizer provide a useful second reading?

Reader's [shape search](../../results/READER-AMOUNT94.md) returned nine
answers on 3,072 amounts and no answer on any compressed amount.
[Three high OCR scores](../../results/AMOUNTS86.md) sometimes supported
the same wrong answer. Test whether a separate number model can
corroborate more *correct* complete amounts while exposing shared
errors on an entirely new development panel. This is a matched
offline study on invented fields. No automatic correction, deployment,
real document, paid API, service, external model or new GPU run.

## New source grid

Use 512 × 80 grayscale rectangles from the same paired Noto families,
amount formats, two contrasts, script patterns and paper construction as
[study 86](AMOUNTS86.md). Before observing any images, fix the
rosters, scripts and exclusions. Check the 148 earlier inventories
from study 91 and the three study 91 stages by digest only. Separate
training and development numeric identities, word families, groups
and renderings. Preserve every label, leading zero, exact script
and punctuation. Sampling may reject collisions and invalid renders
before the panel is frozen. Never select on ink detection or OCR.

Training has 12,288 positive sources using the same balanced factors
as the [study 86 supplement](AMOUNTS86-TRAIN.md) with new values.
Use both the amount and its bare digits. Half the sources have both
views clean and half have both compressed once at quality 52 or 82,
equally. Add 6,144 negative examples, half compressed, comprising
2,048 alphanumeric codes, 2,048 two-amount controls, 768 ordinary
Bangla and 768 ordinary English words and 512 blanks. Each negative
is one input. The resulting training set has 30,720 images.

Development follows the study 86 design with new source identities.
Keep all 1,536 amounts and digit twins, 384 codes, 192 ordinary words
per language, 128 pairs and 64 blanks. Each has an original and a
JPEG 65 capture, for 8,064 images. The sizes and capture quality
differ from the training grid. Keep only anonymous images and a
digest-ordered manifest at inference. No reading receives the type,
label, ink box, length, corresponding capture or paired result.

## Separate learned check

Start two convolutional readers from scratch on CPU with seeds
9601 and 9602. They receive whole rectangles. Subtract every grayscale
sample from the maximum in its image, divide by the intensity range
clamped below at 16 and round the clipped result scaled to 0–255
to nearest even. Retain the full image including paper. No OCR
geometry, cuts, layout scores or text enter the model. Both readers
use the same data and architecture. Their errors may be correlated.

* Begin with 2 × 2 pixel unshuffle. Use 3 × 3 convolutions with
  one-pixel padding, output widths 12, 24, 32, 48 channels and
  vertical/horizontal strides (2,1), (2,2), (2,1), (1,1).
  Collapse the remaining five rows with an unpadded 5 × 1 convolution
  to 64 channels. Each convolution has no bias and is followed by
  batch normalization and SiLU. Retain all 128 horizontal frames.
* Add four residual blocks, each a width-three 64-channel convolution
  at dilation 1, 2, 4 or 8 with matching padding, batch normalization,
  SiLU, width-one convolution and batch normalization. Both
  convolutions have no bias. Apply SiLU after each residual addition.
  A linear projection at each frame predicts blank ID zero then
  `0123456789০১২৩৪৫৬৭৮৯.,৳` in that order. Set only the initial blank
  bias to two. Separately concatenate temporal mean and maximum,
  use a 64-unit linear layer with SiLU and a single linear logit
  for the field containing one supported number. Use PyTorch default
  initialization otherwise.
* Optimize mean length-normalized CTC loss on positive images only,
  plus 0.5 times mean binary cross entropy with logits on all images.
  Use zero CTC contribution if a batch has no positives. Use all
  frames, no augmented view or target-dependent crop. Use 20 epochs,
  reshuffling the digest order using a CPU generator seeded at 96000
  plus the model seed. Use batches of 64 without tails for 9,600
  steps. Deterministic FP32 on four threads, AdamW weight decay
  0.01, global norm cap five, warm up linearly through step 480 to
  0.002 then decay on a cosine to 0.0001 at step 9,600. Lock the
  two final states and all orders before observation. No fit selection.
* Use 64-image batches in digest order. Decode greedily with the
  first ID on ties, collapse adjacent repetitions then remove blanks.
  Keep both unedited raw sequences and logits for the eligibility
  decision. Offer a second reading only if both binary logits are
  strictly positive and both nonempty transcripts match exactly.
  No grammar, length, agreement with OCR or probability threshold
  enters that decision.

## Frozen controls and comparisons

On every development image use the separate [Reader observer](../../eval/reader_amount94.py)
at Reader `704f612`. Tight is the comparison. Keep Pad descriptive.
Re-observe the frozen Marks and Joint study 86 fits for all three
seeds on CPU with fixed batch 32 and unmodified field geometry.
Require original model lock and checkpoint hashes. All controls and
learned answers must be sealed before joining references. Recheck
every box and prediction order. Compare each token literally in NFC.
A corroboration requires both check and OCR to agree with a nonempty
complete string. For correctness the OCR region must also have at
least 0.50 intersection over union with the sole target. A missed
region or a wrong box is never rescued. Apply the same shared wrong
literal, challenge, recovery and inconclusive definitions as in
[study 94](../../eval/READER-AMOUNT94.md). Report wrong corroborations
even when the OCR score is low. Count all checker offers on controls
as out of scope, including when they match OCR. Preserve raw responses
even if withheld.

Primary is **learned check minus Tight in correct corroborations**
per 100 amount readings, pooled over the three Marks seeds and both
captures. Report exact counts on 9,216 readings, paired gains, losses
and 95% limits from 5,000 resamples of the 1,536 source groups with
replacement in sorted digest order, keeping views, readers and seeds
together. Use NumPy PCG64 seed 9601 and linear percentiles. Report
individual checker reads, refusal causes, controls and per-seed
results. Separate clean and JPEG, grouped and bare, digit patterns
and digit-only views. Count false matches at OCR score ≥0.99 and
unanimous high wrong answers across seeds. Repeat descriptively on
Joint. No selection by secondary results.

Advance only to fresh research if the primary lower limit exceeds
zero, at least half of all Marks attempts are correctly corroborated
in **each** capture condition, and there are no wrong corroborations
on amounts or digits in either OCR family and no learned offers on
negative controls. Require an independent reproduction. Neither a
zero observed count nor a lack of comparable cases establishes
safety. Never overwrite an OCR result, authorize service access or
treat these invented fields as release pages.
