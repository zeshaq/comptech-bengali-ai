# Can a single Latin letter stop an incorrect numeric suggestion?

The [separate number readers](../../results/VERIFY96.md) returned
numbers for five code images. Their code examples contained two
letters. A caller may supply a number with one letter anywhere,
including either end. Compare two fixed image-only reasons to withhold
a numeric suggestion. A veto cannot propose, alter or restore text.
Preserve the raw readings and all existing checks. Use only new,
invented 512 × 80 grayscale fields. Keep all sources, examples,
weights and individual answers in private, owner-only storage.
No existing development observations, real scans, accelerator,
service, paid API, live correction or release evaluation.

## Matched data

Extend the [study 96 exclusions](VERIFY96-RUN.md) by its ten digest
inventories per split. Read digests only. Keep the eleven incomparable
historical crop inventories marked unknown. Use the study 91 train,
fit and development first-byte bands, leaving the blind band unused.
Keep group, numeric, script and case spellings, zero-stripped and
padded aliases, family, ink, compact ink, exact labels, PNG and pixel
identities separate across groups, panels and authorized comparable
historical lists. Reserve the union of related keys within each
source, including the decimal key with the letter removed. The latter
can share a zero-stripped identity with its own companion. Pair controls
also reserve the concatenation. Do not condition inclusion on any
learned score, foreground search, eligibility or recognition.

Each group supplies three related views. Start with a literal number,
preserving leading zeroes and script. Render its digits, its bare or
grouped amount and a code replacing exactly one digit of the **already
spelled digits** with one Latin letter. Keep other characters and
their order fixed. Use ordinary font shaping, the four paired study
86 faces, the same paper and placement jitter for the three views.
Keep a single-letter center in the training manifest only, using the
renderer's original horizontal advances, run origin and final placement.
This approximate center is supervision for local evidence, never
a crop input or an inference hint. Use all 52 ASCII letters and first,
last and interior positions, balanced within one count globally.
Rotate lengths 8, 10 and 12 and both initial scripts in mixed groups.
Check realized counts and report. Preserve all literal forms and boxes.
Make separate anonymous images with only the five blind manifest keys
in ascending digest order at observation.

* Train on 12,288 sources. Cross face, study 96 training size and
  contrast, four script patterns, both amount formats, leading zero
  present or absent, and 12 repetitions per cell. Each source has one
  capture, half original and one quarter each JPEG 52 and JPEG 82.
  Use the same capture for all three views. Total 36,864 fields.
* Fit cutoffs on 1,024 other sources at four sizes and two contrasts
  within the training grid. Use the same factors with two repetitions
  and two captures per view, original and JPEG 65. Total 6,144 fields.
* Development uses another 1,024 sources with study 86 development
  sizes and contrasts, original and JPEG 65, the same factorial grid
  and two repetitions. Include 384 two-letter codes, 128 two-amount
  controls, 192 words in each language and 64 blanks in both captures
  with fresh identities, following study 96. Total 8,064 fields.
  Require the raw control and two vetoes on every image. Seal the
  panel before training. No tuning or replacing failures on this set.

## Two fixed checks

The common unguarded control is the final pair of study 96 number
readers with the original agreement and eligibility rules and
preparation. Neither model is updated. Require the original lock
`f7b6009d1c9e340e4dbda97c0208273acfc3673df2e9aecb0e7c07d960848a7c`.
No OCR model scores or metadata enter either veto.

**Local, primary.** Use the study 96 contrast normalization, scale to
[0, 1], unshuffle by two, and use four 3 × 3 convolutions, padding one,
with 12, 24, 32 and 48 channels and strides (2,1), (2,2), (2,1),
(1,1). Collapse height with a 5 × 1 convolution to 64 channels.
Follow with one width-three convolution to 64 channels, padding one.
Each hidden convolution has no bias, then batch normalization and SiLU.
A biased 1 × 1 projection gives one letter logit per four-pixel step.
Take the maximum over the 128 steps at inference. No whole-line
pooling before this maximum. Use the ordinary framework initialization.

Train a fresh network on all 36,864 images. Mark three consecutive
frames centered on floor(letter center / 4) as positive on single-letter
examples. The rest and every frame of the legitimate numbers are
negative. Minimize mean binary cross entropy with positive weight
127. Use deterministic four-thread CPU FP32, seed 10001, training
permutations from a persistent separate CPU generator seeded 100001,
digest order before shuffling, batch 64, AdamW weight decay 0.01,
norm cap five. Use twelve epochs, 576 steps each. Warm up linearly
through step 576 to 0.002 then cosine decay to 0.0001 on step 6,912.
Keep only the final state. No augmentation or early stopping.

**Pooled, secondary.** Inference mode, frozen study 96 readers,
seed 9601 then 9602. Concatenate the two vectors entering their
eligibility heads, temporal means and maxima, 256 coordinates total.
Fit one L2 regularized logistic regression with intercept to indicate
a single letter, using standardized training features in FP64,
scikit-learn StandardScaler and LogisticRegression, C=1, lbfgs,
tolerance 1e-8 and maximum 2,000 iterations, no class weighting.
Use the decision function. Report convergence. Never use this
secondary comparison to select the method or threshold.

For both methods, freeze final parameters and orders before observing
the cutoff panel. Use digest order and batches of 64 for evaluation.
Fit each threshold once as the maximum score of **all** legitimate
digit and amount captures in the cutoff panel, regardless of other
readers. Veto only scores strictly greater than the threshold.
Record vetoes on every code even when no suggestion was made. Seal
both cutoffs before observing any development field. Reobserve the
original six study 86 Marks and Joint controls in the fixed study 96
CPU configuration on all new development images. Seal all outputs
before joining references.

## Evaluation and decision

Primary is unguarded minus Local in the percentage of one-letter
code images receiving a number offer on the 2,048 paired captures.
Report changed sources, both captures, code positions, scripts, lengths,
leading zeroes and letter case. Use 5,000 paired PCG64 resamples
of the 1,024 complete source groups in sorted digest order, seed
10001, linear percentiles for 95% limits. Separately report coverage
of the local test on *all* codes, false vetoes on genuine fields and
loss of legitimate offers. Score correct corroborations, shared
mistakes, misplaced agreements, recoveries, challenges, high-score
and unanimous errors in the [original terms](VERIFY96.md). Preserve
exact digit script and leading zeroes. Report negative controls,
including agreement between a spurious offer and the original OCR.

Advance only to fresh research if the lower limit exceeds zero, no
Local offer survives on **any** code or other negative control, no
previously correct offer, correctly positioned corroboration or
recovery is lost on any real number in the panel, neither OCR family
shares an incorrect amount or digit string with Local, and Marks
correctly corroborates at least half of amount readings in each
capture. Count correctly read numbers lost even if the original OCR
was wrong. Require independent reproduction. Holds apply across
both formats, scripts, captures, seeds and both numeric views.
Separate a lack of comparable cases from success. No safety,
service eligibility or writer generalization claim follows.
