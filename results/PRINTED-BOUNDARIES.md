# Word boundaries under tight spacing and weak ink

## Prospective comparison · 17 December 2026

The original scratch model often missed faint [independent lines](PRINTED-EVIDENCE.md)
or merged tightly spaced [validation words](PRINTED-CONFIDENCE.md).
Those sets are closed. This study uses new invented inputs. Its primary
comparison is the [combined mask and gap view](../finetune/printed_words/ADAPTIVE-BOUNDARIES.md)
against the original on the same blind crops. Keep the two individual
changes as controls. All four use the same checkpoint, including the
learned gap classifier, original zero-logit boundary and greedy CTC.
There is no confidence filter or automatic correction.

**Second comparison after development.** Train the boundary classifier
on shortened spaces and compare it with a continuation on unchanged
training images for the exact same number of updates. Hold the reader
weights fixed. Cross both heads and the original head with the adaptive
mask alone and a new foreground and contrast estimator. Compare the new
training to its replay control under the same new estimator. Retain the
original head and both masks to identify trade-offs. Use the original
gap context for all six. Reuse the existing mask-only result for the
overlap. Keep this analysis separate from the original four modes.
Report every arm. No new model receives a release decision or a
transferred calibration.

## Inputs and denominators

The [generator](../finetune/printed_words/boundary_render.py) at
`3ddc889` uses the pinned RAQM environment and eight Noto font files
from the [confidence study](../finetune/printed_words/CONFIDENCE.md).
Group by an original sequence of zero to seven words. Reserve spelling
families by hash, ignoring case, exterior punctuation, numeral script,
grouping and initial zeroes in the family key only. Rebuild the prior
generator's families and exclude them. Check earlier training word
variants against digests and complete nonempty lines and PNGs against
the prior opaque inventories. This is a check on supplied sets only.
Common letter sequences, fonts and invented word components can recur.

| Quantity | Development | Blind |
| --- | ---: | ---: |
| Original groups | 512 | 1,536 |
| Distinct word families | 1,792 | 5,376 |
| Images | 3,456 | 10,368 |
| Positive / blank images | 3,328 / 128 | 9,984 / 384 |
| Reference words | 14,080 | 42,240 |
| Reference interword spaces | 10,752 | 32,256 |
| Digit-bearing words | 4,012 | 12,540 |
| Words containing virama | 2,088 | 6,156 |

* Cross plain or marked paper, strong or weak ink, and regular or
  narrow spacing. Omit the spacing change for one word and omit both
  spacing and ink changes for blanks. Every length and treatment cell
  has 64 development and 192 blind images. Compare spacing only on
  multiword lines. The original sources are the sampling units.
* The plain background has grayscale 222–250. Weak ink subtracts
  29–56 levels. The darkest possible plain weak pixel is 166, beyond
  the original foreground threshold ceiling of 155. This deliberately
  tests an extreme failure. It cannot estimate moderate contrast or
  frequency of low-contrast documents in practice.
* Marked backgrounds add shading, noise and one of a rule, dust,
  frame or crease. The shading and noise depend on image width.
  Tightening spacing on marked views also changes the exact backdrop.
  Varying the ink strength can move a measured edge by a pixel. Use
  each rendering's own reference bounds.
* An independent pixel reconstruction checked all 13,824 images and
  every one of the 56,320 original positions, including spacing, blank
  pixels, masks, fonts, placement, exact half-open edges and duplicates.
  Actual observed narrow spaces span 1–8 pixels and regular ones 6–24.
  Each individual positive gap shrank in its own pair.

| Artifact | SHA-256 |
| --- | --- |
| Stage summary | `ee059c13cda8cbcd80b051898dba00cd0dc93214daf4e5954c4d44bc2f6e6f45` |
| Development blind inputs | `cb262e2b84dd14ffca3644d4f43838f2699190d5c7953029012bb8cd99971601` |
| Development references | `762519dff9c14e39d853b4b453b921fc303ea7388d6b249c60c1af9b091da7dd` |
| Blind inputs | `4d34459cfac730bf40d3050ba3d8dd24eeeb9d385a47c24e3ec0d640ef3bdb04` |
| Blind references | `401b88d01cb7c6df793048fc03f46d987d74d3a02b83ef8fb81cb2d85cd3918e` |

## Scoring

The [evaluator](../eval/boundary_trial.py) at `6763f16` binds all four
summaries before reading labels, verifies projected observations,
recomputes the masks and checks cut counts and word rectangles. It
requires the original batch 32 and a common L40S. Its primary endpoint
is an exact, located word over **all reference words**, using text-blind
one-to-one IoU ≥ 0.5. Exact lines require every original word in
position and order, no extras and literal equality. This metric does
not add a separate line extent test. Count extra words, blanks,
digit-bearing words, leading zeroes and script-only digit changes.
Digit diagnostics use decimal subsequences. Record paired gains and
losses. For a descriptive interval draw whole groups with replacement
2,000 times with NumPy seed 1217, retaining all their views. Use sorted
entries 50 and 1,949 of the pooled percentage point changes, zero-based.

A secondary diagnostic counts a reference space when an observed
column gap spans its midpoint. Count at most one midpoint per gap.
A wide gap can span several due to missed ink. Midpoint coverage alone
does not establish precise word boundaries.

## Development results

| Mode | Correctly read and located | Missed / wrong / extra | Complete lines | Blanks empty | Exact digit sequences | Warm seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,538 | 11,323 / 219 / 3,431 | 579 | 80 | 719 | 4.47 |
| Mask only | 5,140 | 8,415 / 525 / 2,434 | 1,134 | 128 | 1,465 | 9.29 |
| Gap only | 3,059 | 10,712 / 309 / 3,409 | 639 | 80 | 844 | 4.74 |
| Both | 6,217 | 7,134 / 729 / 2,390 | 1,256 | 128 | 1,729 | 9.43 |

The combined change recovered 3,698 words and lost 19 versus original.
It gained 690 lines and lost 13. The paired increases were 26.13 points
for words (95% interval 24.96–27.37) and 20.34 points for lines
(19.00–21.70). On strong, regular plain views it fell from 429 to
422 exact lines out of 448. Extra digit-bearing regions increased from
394 to 534, and four multi-digit words lost an initial zero. Unmatched
digit-bearing emissions are distinct from matched readings that acquired
digits. The latter rose from 31 to 94. Timings include image load,
segmentation and recognition. The number of emitted words changed.

An independent integer-IoU replay reproduced all counts and paired
intervals. The original mode produced byte-identical observations to the
unchanged observer on all development images. Among 3,620 crops with
identical image and rectangle across original and combined modes, five
had different readings. Word batch composition can change. Those five
did not change exact word scores. Development lock SHA-256
`ecd3751bd39785eaf0ceb0841992eb6d16255940634cdeb67ec2b5c0e57c260c`,
report `4789c3798c7619a9a8676cf673b7b9c5b4b00ad744c9d57e63731b6c51618d7f`.

## Blind comparison · 17 December 2026

**The combined change recovered 11,262 correctly located words and
lost 58.** With the same model and decoder, exact word recall rose
from 17.62% to 44.14%. This pool was deliberately hard. It does not
estimate the frequency of these failures on customer documents.

| Mode | Correct / 42,240 | Missed / wrong / extra | Lines / 9,984 | Empty / 384 blanks | Digits / 12,540 | Warm s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 7,442 | 34,134 / 664 / 10,664 | 1,692 | 242 | 2,200 | 12.69 |
| Mask only | 15,148 | 25,492 / 1,600 / 7,459 | 3,337 | 384 | 4,541 | 26.82 |
| Gap only | 9,149 | 32,151 / 940 / 10,468 | 1,896 | 242 | 2,610 | 13.54 |
| Both | 18,646 | 21,315 / 2,279 / 7,094 | 3,746 | 384 | 5,378 | 27.06 |

The paired increases were 26.52 percentage points for words (95%
interval 25.79–27.23) and 20.57 points for lines (19.81–21.38).
Of the complete lines, 2,083 were gained and 29 lost. On the 1,344
strong, regular plain lines alone, original scored 1,300, both scored
1,287. Empty positive responses fell from 3,037 to 528, but extra
digit-bearing regions rose from 1,151 to 1,528. Matched nondigit words
acquiring digits rose from 96 to 317. Cases whose only numeric change
was a lost initial zero rose from one to six. Of 10,828 identical
rectangles, 19 changed text, none changing digit sequences or exact
word status. Batch composition can change when crops differ elsewhere.

## Training with short spaces

The [paired input builder](../finetune/printed_words/cut_training_data.py)
used only the 33,792 original training images. It derived 309,747
candidate spaces, of which 43,008 separated words. For a second view
it shortened 43,000 interword spaces in the 12,288 multiword lines.
It preserved every pixel in the binary foreground mask. The removed
columns were not always white in the grayscale source. An independent
check found 105,588 non-paper pixels in those columns and 25,408
columns overlapping the reference ink rectangles on 10,600 lines.
These views were used only for cuts. Widths within words stayed fixed,
but 63,360 of 266,739 within-word context images changed because they
can show a nearby word. Both CPU builders reproduced the same arrays.

[Training](../finetune/printed_words/train_cuts.py) at `fc28e0c`
continued the 54,929 boundary parameters, freezing the entire
recognizer. For **replay** present each original twice. For **narrow**
present one original and one second view. Both started from the same
weights with the same example order, batch 512, seed 1217 and 9,680
updates over eight epochs, 4,955,952 presentations. An initial strict
run stopped before the first update because the CUDA adaptive pooling
backward path was unavailable under deterministic execution. The
retry kept the forward operation and used its exact disjoint 2×2
gradient on a fixed 2×4 input. Training took 57.58 and 56.87 seconds,
respectively, with 1,390 MiB peak reserved in each case. Reader tensor
hashes matched before and after.

The [observer](../finetune/printed_words/read_cuts.py) at `a68d222`
crossed those heads and the original **parent** with two choices.
**Mask** uses the earlier adaptive foreground method alone.
[**Robust**](../finetune/printed_words/robust_ink.py) also estimates
paper shade, sensor noise and a text band. It can change grayscale
contrast inside a word crop as well as geometry. In this comparison
both use the original gap context. A head comparison within a method
holds candidate positions fixed. Mask + parent reproduced the original
mask-only observation bytes on both splits.

| Foreground + head | Dev words | Dev lines | Blind words | Blind lines | Extra words | Blind digits | Warm s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mask + parent | 5,140 | 1,134 | 15,148 | 3,337 | 7,459 | 4,541 | 26.84 |
| Robust + parent | 7,658 | 1,769 | 23,068 | 5,385 | 4,304 | 6,847 | 26.44 |
| Mask + replay | 5,137 | 1,127 | 15,143 | 3,336 | 7,242 | 4,516 | 26.85 |
| Robust + replay | 7,656 | 1,763 | 23,008 | 5,374 | 4,315 | 6,786 | 26.63 |
| Mask + narrow | 6,782 | 881 | 20,260 | 2,634 | 12,792 | 6,277 | 28.34 |
| Robust + narrow | 10,185 | 1,408 | 30,810 | 4,211 | 12,043 | 9,468 | 28.98 |

All six kept every blank empty. Warm times cover the 10,368 blind
images once on a single L40S. Blind peak allocations ranged from 261
to 434 MiB, with 1,146–1,838 MiB reserved. The robust method with the
unchanged parent gained 8,003 positioned words and lost 83 against
mask + parent. That is +18.75 points (18.11–19.43). It gained 2,059
lines and lost 11 (+20.51 points, 19.86–21.21).

### Why the narrow head falls short

On robust foreground, training with shorter spaces raised positioned
word recall by 18.47 points (17.26–19.61). It recovered 11,759 words
and lost 3,957 against replay. Precision fell from 81.42% to 63.72%.
Complete lines fell by 11.65 points (−13.75 to −9.53), with 1,257
gained and 2,420 lost.

| Robust method | Exact regular multiword / 4,608 | Exact narrow / 4,608 | Singletons / 768 | Correct cuts / 32,256 | Extra cuts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent | 4,414 | 208 | 763 | 18,260 | 80 |
| Replay | 4,414 | 197 | 763 | 18,203 | 70 |
| Narrow | 2,158 | 1,369 | 684 | 29,731 | 8,637 |

Every reference space had a candidate in the robust method. Of 19,437
identical boxes, none changed text between replay and narrow. Exact
whole digit-bearing words rose from 6,697 to 9,333, while extra regions
with digits rose from 1,188 to 2,622 and single leading-zero losses
from zero to 16. No method made an isolated script-only digit error
on this pool. Numerical errors remained common. Keep narrow training
experimental and test whole-line context on a new corpus.

Independent scoring reconstructed all ten runs from the pixels and
verified 282,645 returned regions, all paired counts and all 15
intervals. In each original-foreground run 299 candidate gaps spanned
more than one reference midpoint. The adaptive method had 12 such gaps
per run. The robust method had none. Every one was selected. Each gap
contributed at most one correct cut.

## Evidence and replay

The [second evaluator](../eval/cut_trial.py) at `a47c9b8` checks all
six ordered summary hashes, proof of the unchanged recognizer and
replayed geometry, plus the first lock. Every report was sealed before
joining its blind labels. Use fresh private folders and the isolated
[lab procedure](../docs/OCR-BENCH.md). Only invented training arrays
and blind input images are needed on the GPU machine.

| Artifact | SHA-256 |
| --- | --- |
| Primary blind lock | `45877fbfd512a4f415b5f9fed93476ca2967de5c8be0291a1eaa7f0410894d94` |
| Primary blind report | `88c7142bbf1a88285714df70eeebad93dbbd4fa15659ef4bca5ce04dfc67005b` |
| GPU-host training input proof | `01ccd5cfb47a1221c916e312522e812c5a54fb320af6907a93380f8bed2a2e42` |
| Replay weights | `fd5e851752d1d82e9171e96bcf8e1bc75bbd0e5aaccde7cbb7f6365a7e956d12` |
| Narrow weights | `e51e6a77ccdbbdf9cff079504941f39e45f2993918957a35f8b2c2526ec99040` |
| Second development lock | `cb639b5913fd0fa0164086d8ca2d8d06769800f27018397cf3d342ebb0d4f855` |
| Second development report | `d562df130777406f7062e4c9e38eeb02bf8e20c328eadd100dc7c918a8119651` |
| Second blind lock | `aaecbae0b42d787b31e3c705fb0de9a8c446cf3e7e3ebf0b9768123045ea9ef8` |
| Second blind report | `a3c339be7c0e3aa71c36ea1c6525e52390805863bbdcb368e0eb1f1db270a78a` |

```sh
# Original invented training split. Freeze its generated receipt before training.
P=finetune/printed_words
python3 -B "$P/cut_training_data.py" "$TRAIN" "$VIEWS"
CUBLAS_WORKSPACE_CONFIG=:4096:8 python3 -B "$P/train_cuts.py" --arm "$HEAD" \
  --parent "$PARENT" --inputs "$VIEWS" --receipt "$RECEIPT" --out "$NEW_HEAD"

# Follow ADAPTIVE-BOUNDARIES.md for original, mask, gap and both, in that order.
# Next run parent, replay and narrow, each with mask then robust.
# Pass --weights only for replay and narrow.
python3 -B "$P/read_cuts.py" --head "$HEAD" --mask "$MASK" --model "$PARENT" \
  --input "$INPUTS" --input-sha256 "$INPUT_SHA" --out "$NEW_RUN" --weights "$HEAD_DIR"

# On the workstation use the reviewed SHA from each seal and verify the summaries.
python3 -B eval/boundary_trial.py seal "$SPLIT" "$STAGE" "$RUNS" "$FIRST_LOCK"
python3 -B eval/cut_trial.py seal "$SPLIT" "$STAGE" "$RUNS" "$FIRST_LOCK" "$LOCK" --first-sha "$FIRST"
python3 -B eval/boundary_trial.py score "$SPLIT" "$STAGE" "$RUNS" "$FIRST_LOCK" --lock-sha "$FIRST"
python3 -B eval/cut_trial.py score "$SPLIT" "$STAGE" "$RUNS" "$FIRST_LOCK" "$LOCK" \
  --first-sha "$FIRST" --lock-sha "$SECOND"
```

Run directories are `boundary34-SPLIT-MODE` and `head36-SPLIT-MASK-HEAD`.
These evaluators bind this experiment's exact files. Fresh training
runs, including those with new timing metadata, require separate
reviewed hashes. Do not replace the archived evidence.
