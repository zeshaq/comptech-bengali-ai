# Can an independent picture of the numbers reveal risky line readings?

In [a synthetic comparison](../../results/REVIEW81.md), twelve
high-scoring readings sometimes agreed on missing, split or merged
numbers. On an entirely new synthetic panel, test whether learning
where numbers appear can catch more of those failures at the same
review cost. This is an offline development study. No decisions about
actual callers, production thresholds or eligibility. Never change a
word, propose a replacement or hide the original reading.

## One detector, one reader, two risk models

* Start from the [study 89 layout](PANEL89.md) with 21 distinct bands
  and 16 supplied page maps per source. Use **1,024** new source groups
  for training the detector, **512** other groups for fitting the risk
  functions and **512** more for measuring outcomes. Replicate the
  factorial cells four, two and two times with fresh material. Keep all
  variants of a group together. Use split-specific ranges of the first
  SHA-256 byte for word families and decimal values. Authenticate the
  148 earlier opaque inventories. Extend the compound suffix list before
  sampling. Expand the control canvas range to avoid earlier blank
  images. Require distinct full images, source phrases and numeric
  identities across splits. Reusable words can recur within a split.
  Preserve the historical ruled controls. The old uncut field estimator
  maps rule-only controls to the same normalized crop. Count these
  separately and exclude all overlaps of its positive crops. This
  estimator supplies no pixels or scores to either model.
* Use all 21,504 training images, including controls, with three maps
  of their labeled numeric words. The auxiliary network receives only
  grayscale pixels. No OCR labels, OCR predictions, fonts, word types,
  count, spacing labels or information about any other rendering at
  inference. A reference word is numeric if it contains a decimal digit.
  A price includes its point. A stock code includes its letters.
* Use the [fixed Varied head](SPACING78-RUN.md) from study 59 and the
  same mixed reader at seed 1217 as study 81. Retain the original robust
  foreground, every gap and word, raw CTC scores, empty emissions and
  boxes. Use digest order, batches of 32, at most 1,024 gap views and
  192 word crops per pass. Process all 10,752 anonymous fit images.
  After freezing the models process all 10,752 development images
  identically. Use a four-thread deterministic FP32 CPU observer to
  avoid competing for the GPUs. These results can differ numerically
  from older L40S trials. Both arms always use the exact same readings.
* Freeze the data recipe, model and scoring code before opening the
  dev observations. Verify inputs and states again after reading.
  No checkpoint selection, thresholds from targets, error analysis
  to retune a method or repeats based on the observed result. Seal
  predictions and the anonymous ordered referral list before scoring.
  No real documents, historical holdout labels, services, third-party
  APIs or new pretrained assets.

## Predicting numbers from the band

Resize the entire grayscale band to 1,024 × 64 with bilinear Pillow
sampling. Before resizing, subtract every pixel from the paper estimate
(the maximum), divide by the full range clamped below at 16 and round
to the nearest 8-bit level. Convert to FP32 in [0,1]. No cropping,
threshold, rotation, augmentation or font identification.

Predict occupancy, first column and last column on 512 uniform bins.
Map each half-open numeric horizontal span [x,u) from the original
width W to bins floor(512x/W) through ceil(512u/W)−1 inclusive. Take
Boolean unions per channel, including touching boundaries. Report
colliding starts or ends. Keep all nonnumeric bands and controls
as three zero maps. Only the training process receives target maps.

Use a compact convolutional network. A 5 × 5 stage with stride two
gives eight channels. Three 3 × 3 stages with vertical stride two
and horizontal stride one give 16, 24 and 32. Use symmetric padding,
four-group normalization and SiLU after each convolution. Reduce
height by averaging. Add six residual blocks with 32 channels,
kernel three and dilations 1, 2, 4, 8, 16 and 32. Use one normalized
convolution, SiLU and a pointwise projection per residual. Finish
with a linear three-channel pointwise output. No language features.
Optimize the mean binary cross-entropy over all positions and channels
with positive weights 6, 128 and 128. The output is an uncalibrated
signal. Subtract the log positive weights and apply a sigmoid for
the comparison with emitted numeric spans.

Train two independent seeds 9101 and 9102 from scratch on CPU. Use
default PyTorch initialization, FP32, deterministic algorithms and
a fresh CPU generator per seed for reshuffling from digest order at
every epoch. Train exactly 16 epochs with batch 64 (336 batches each),
AdamW at weight decay 0.01, global gradient norm clipped to 5, linear
warmup for the first 336 steps to 0.002 then cosine decay to 0.0001
at step 5,376. Retain only the final states. Use the arithmetic mean
of the two sets of three transformed maps. Report training and
observation time, parameter count, memory and independent state checks.

## Review budget

Fit both logistic regressions on the **same** 10,752 calibration bands.
The binary target is at least one failed numeric field or extra
numeric claim under [study 81](REVIEW81.md). Fit the full-batch
standardized Newton solver from [line confidence](../../eval/line_confidence.py)
with unit L2 penalty and an unpenalized intercept. The output head
receives the existing line terms, an explicit empty-list indicator,
numeric-word and decimal counts, numeric-region coverage, word and
gap score extrema, margins for cuts involving numeric words, numeric
aspect ratios, script and punctuation indicators. Zero-fill absent
measurements. For the visual head append the maps' sums, peaks,
disagreement with the emitted numeric spans, missed peaks, unmatched
regions and uncertainty terms. Freeze the exact feature formulas and
detector states before fitting either regression.

1. **All** refers nothing. Record every error.
2. **Confidence** ranks by one minus the lowest word score. An empty
   emitted word gives risk one. An empty list gives zero.
3. **Output** ranks by the OCR-only regression.
4. **Visual** ranks by the regression with the independent numeric maps.

For the last three refer exactly 1,075 distinct development bands
(floor of 10%) in descending risk order with ascending input digest
as the only tie breaker. Record how many tie at the boundary. Rank
before opening labels. Reuse the same decision on every appearance
of a band. Treat this fixed review batch as an offline resource
allocation. It gives no calibrated threshold for a future single
request. Show the Brier score and ten fixed-width reliability bins
for the presence of at least one issue before referral.

## Predeclared decision

The **primary** difference is Visual minus Output in unflagged
failed fields plus extra numeric claims per 100 reference fields
over all distinct bands. Keep every field, including those referred,
in the denominator. A field must be located, isolated and read
exactly in NFC. A script-only change fails. Count extras separately
as in study 81, even if the same band already has a failed field.
Report both the burden and the number of affected bands. A passed
band with any issue counts as high-scoring if every emitted word
has nonempty text and a score of at least 0.99. An empty list
satisfies that condition. Retain all controls. A complete automatic
page requires every band passed and every reading and partition
correct. Do not impute a human result.

Use 5,000 paired draws of 512 entire source groups with replacement,
sorted by group key with NumPy PCG64 seed 9101. Condition on the
actual frozen referrals. Do not rerank within a draw. Use linear
2.5 and 97.5 percentiles. The interval describes this assignment,
conditional on these models and synthetic designs. Show the positive
and negative changes separately, by role and spacing, plus zeros,
target script, complete pages, words, controls and calibration.

Only carry the visual method to a new independent research evaluation
if the upper primary limit is below zero, the numbers of automatically
correct fields, correctly read words and complete automatic pages do
not decrease, and the numbers of unflagged failed fields, extra
claims and high-scoring failed bands do not increase. All comparisons
use Output at the identical budget. Regardless of direction, retain
the original outputs and require independent numeric evidence before
any automatic use. Presence alone cannot verify a digit.
