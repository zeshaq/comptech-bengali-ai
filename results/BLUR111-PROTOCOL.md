# Blur 111 protocol · training the printed reader on blurred lines

Written on 19 December 2026 before any model was fitted and before
any page of the test panel was rendered or read. This is a development
measurement. It cannot qualify a model and is not the proposed
[pilot test](../docs/ACCEPTANCE.md). The owner approved training runs
on 19 December. See the [decision log](../docs/DECISIONS.md).

## Question

The frozen `syllable-27` reader has never seen a blurred line. Its
[training](../finetune/printed_words/README.md) varies only small
shifts of size and slant, stroke gain and noise. From about 0.75 pixel of blur it changes numbers
silently, mostly a comma read as a full stop
([Pages 108](PAGES108.md), [Pages 110](PAGES110.md)). If the same
recipe is fitted on the same lines with half of them blurred, does the
blur knee move on new pages, without a loss on sharp pages?

## What was looked at before writing this

* The 1,056 page observations of Pages 107 to 109 and the Pages 110
  report, all read by the frozen reader.
* One page of Pages 110 rendered again at four blur strengths and
  passed through the reader's own word preparation, with no model. A
  comma's tail shortens as the blur grows. At 1.2 pixels the tail fell
  outside the prepared word image, because the word box follows ink
  darker than a threshold. Training cannot restore pixels that the
  preparation removes. The `blur125` arm below is expected not to
  improve, and that expectation is stated here before the read.

## The one change

The [stage builder](../finetune/printed_words/blur111_stage.py) copies
the two frozen training stages, 33,792 lines of words and 60,000
syllable words. For each training line a seeded draw on the line's own
identity chooses with probability one half whether to blur it, and a
Gaussian radius between 0.5 and 1.2 pixels. Labels, order and
development lines are untouched. The blur is applied to the line image
before the reader's own ink detection and word preparation, as it
would be on a page. A chosen line is left sharp if the unchanged
loaders would reject its blurred pixels under its labels. That check
uses labels and the fixed ink rule, never a model.

The built stages blurred 16,946 of 33,792 word lines and 30,119 of
60,000 syllable words. Twelve chosen lines were left sharp. The
unchanged loader read the blurred word stage with the same 75,776
labels and changed 38,027 word images.

| Stage | Summary SHA-256 |
| --- | --- |
| Words, original | `3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a` |
| Syllables, original | `9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8` |
| Words, half blurred | `c33010e7efa6748c5fdca1855efc9eec8efeae6e60bcfb11d1a4323989865d8f` |
| Syllables, half blurred | `05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa` |

## Fits, fixed before training

Six fits from random parameters with the unchanged
[trainer](../finetune/printed_words/train_scratch.py): 20 epochs, six
boundary epochs, batch 192, peak rate 0.0015, the syllable extension.
The [wrapper](../finetune/printed_words/train_blur111.py) sets only the
stage and the seed.

| Arm | Stage | Seeds |
| --- | --- | --- |
| `control` | The original stages. Seed 1217 is the recipe of the frozen reader. | 1217, 1218, 1219 |
| `blur` | The half-blurred stages. | 1217, 1218, 1219 |

The last epoch is the model. No epoch, seed or fit is chosen by any
result. Each fit runs in a fresh, network-disabled process on the
reserved L40S. After the sixth fit a model lock lists every fit's
weights, configuration and training record by SHA-256 with its final
development count. The lock is fixed before any test page is read.

## Test panel, fixed before training

| Item | Choice |
| --- | --- |
| Reader | The pinned Reader revision of [Pages 104](PAGES104-PROTOCOL.md). |
| Pages | 48 new pages from a new seed. The four Pages 104 layout families and typeface grid. Each numeric token has one digit script and no letters. |
| Arms | `png`, the original. `blur065`, `blur075`, `blur085`, `blur095`, `blur105` and `blur125`, Gaussian blurs stored without loss. `jpeg48`, `noise` and `scan08` as in the [Pages 110 protocol](PAGES110-PROTOCOL.md), with new noise seeds. |
| Models | The frozen `syllable-27` through its unchanged observer, and the six fits through the same observer code pointed at a listed fit. Seven reads of the same 5,400 blind crops. |
| Order | The panel is staged and locked before the first fit starts. Each model reads it once. |

Test blur radii of 0.65 to 1.05 pixels lie inside the training range.
The radius 1.25 lies outside it.

## Reading the result, fixed in advance

`knee` means the arms `blur085`, `blur095` and `blur105` taken
together, 144 pages. `sharp` means `png`, `jpeg48` and `noise` taken
together. Each line is judged for each seed, blur fit against the
control fit of the same seed.

1. **Knee.** The blur fit has at most half as many `knee` pages with a
   numeric error as its control.
2. **Sharp pages.** On `sharp` the blur fit has at most six fewer
   words exact and in position than its control, and no fewer numeric
   words exact.
3. **Training development words.** On the 4,736 sharp development
   words the blur fit's final count is at most ten below its
   control's.

The blur recipe is worth a further test only if all three lines hold
for all three seeds. Otherwise keep the frozen reader and report which
line failed. Meeting every line is a reason for a further test on
other typefaces, sizes and real scans, and nothing more. No fit from
this study is released or proposed to Reader.

## Counts, reported for every model and arm

1. Words exact and in position, complete pages, numeric words exact
   and pages with a numeric error.
2. For each blur fit against its control, and each fit against the
   frozen reader: words, numbers and pages that both read, that the
   second lost and that it gained.
3. The kinds of numeric error, and pages with a numeric error by type
   style.
4. Each fit's final development count and whether control seed 1217
   reproduced the frozen reader's weights.
5. The three lines above for each seed, with their counts.

Confidence scores are not calibrated for the new fits. This study
reports raw readings only and makes no claim about scores or content
validation.

## Stop condition

Six fits, one locked panel, one read per model, one report and one
independent review. No refit, no rerun and no change of recipe, range
or line after the first fit starts. Follow-up ideas go to a separate
request. The proposed 500-page release set stays sealed.

## Known limits

One generator and four type styles, shared in kind with the training
renderer. Synthetic Gaussian blur in both training and test. Three
seeds. Easy single-script numbers. Blur is the only capture fault in
training, so nothing here speaks to noise, compression or real scans
beyond the one `scan08` arm. A model that passes has passed on pages
much like its training lines.
