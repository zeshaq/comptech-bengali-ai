# Sharp 113 protocol · does blur training cost words on sharp pages

Written on 19 December 2026 before any new model was fitted and
before any page of this panel was rendered or read. This is a
development measurement. It cannot qualify a model and is not the
proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Blur 111](BLUR111.md) fitted the printed recipe on lines of which
half were blurred. Under blur its numeric errors fell sharply in all
three seeds. On sharp pages two of its fits read about 90 fewer words
than their controls, and most of that was one word form that occurred
105 times and that even the unchanged recipe read anywhere from 17 to
105 times. That panel had 58 ordinary word forms and could not tell a
real cost from one unstable form.

On a sharp panel with many word forms, and with six seeds, do the
blur fits read fewer ordinary words or numbers than their controls?
And does the gain under blur repeat in seeds that Blur 111 did not
use?

## What was looked at before writing this

The Blur 111 report and its private word listing. No page of this
panel existed. The six Blur 111 fits have never read a page with
these words.

## Fits

Twelve fits and the frozen reader. Six are the Blur 111 fits, used as
they are: `control` and `blur` for seeds 1217, 1218 and 1219. Six are
new: the same two recipes for seeds 1220, 1221 and 1222, fitted with
the unchanged Blur 111 stages, trainer and settings through a
[wrapper](../finetune/printed_words/train_sharp113.py) that only adds
the seeds. The last epoch is the model. No fit is chosen by any
result. After the sixth new fit a model lock lists all twelve fits by
SHA-256 with their final development counts. The lock is fixed before
any page is read.

## Test panel, fixed before the new fits

| Item | Choice |
| --- | --- |
| Reader | The pinned Reader revision of [Pages 104](PAGES104-PROTOCOL.md). |
| Pages | 96 new pages: the four Pages 104 layout families and typeface grid with six draws each, from a new seed. Numeric tokens as in Pages 104, one digit script and no letters. |
| Ordinary words | Every ordinary word is replaced by a form drawn from the reader's own [training word lists](../finetune/printed_words/vocabulary.py), in the same script. With probability one half the form comes from the 297 forms those lists hold out of training, otherwise from the 1,197 forms training uses. A page whose drawn words do not fit its layout is drawn again. |
| Arms | `png`, `jpeg48` and `noise`, the three sharp arms of Blur 111. `blur095`, a 0.95-pixel Gaussian blur, for the second question. New noise seeds. |
| Models | The frozen `syllable-27` through its unchanged observer, and the twelve fits through the same observer code pointed at a listed fit. Thirteen reads of the same blind crops. |
| Order | The panel is staged and locked before the first new fit starts. Each model reads it once. |

The staged panel has 3,047 ordinary words on each arm, 1,498 from
held-out forms and 1,549 from seen forms, across 1,174 distinct forms.
The most frequent form occurs 15 times. Each arm has 816 numeric
words. No page needed a second draw.

## Reading the result, fixed in advance

`sharp` means `png`, `jpeg48` and `noise` together, 9,141 ordinary
words and 2,448 numeric words for each model. Each blur fit is
compared with the control fit of its own seed.

1. **Sharp words.** Summed over the six seeds, the blur fits read at
   most 0.25% fewer sharp ordinary words than the controls, which is
   137 words of 54,846. And in at most one seed is the blur fit more
   than 0.5% below its control, which is 45 words of 9,141.
2. **Sharp numbers.** Summed over the six seeds, the blur fits read no
   fewer sharp numeric words than the controls.
3. **Blur.** In at least five of the six seeds the blur fit has at
   most half as many `blur095` pages with a numeric error as its
   control.

The blur recipe is worth a test on real scans only if all three lines
hold. Otherwise keep the frozen reader and report which line failed.
Meeting every line is a reason for that further test and nothing
more. No fit from this study is released or proposed to Reader.

The margins in line 1 come from the question, not from a result.
In Blur 111 one form was 1.8% of a fit's sharp words, and the control
seeds differed by 1.06% through it. Here the most frequent form is
0.49% of a fit's sharp ordinary words, so one form flipping in one
seed cannot break the second half of line 1, and a form that flips by
chance averages out over six seeds in the first half.

## Counts, reported for every model

1. On the sharp arms: ordinary words exact and in position, split
   into held-out and seen forms, numeric words exact, complete pages,
   pages with a numeric error, and words wrong only in letter case.
2. On `blur095`: the same counts.
3. Word forms on the sharp arms read wrongly at least once, in more
   than half their occurrences, and every time.
4. For each blur fit against its control, and each fit against the
   frozen reader: words, numbers and pages that both read, that the
   second lost and that it gained.
5. Each fit's final development count.
6. The three lines with their counts for each seed.

Confidence scores are not calibrated for the fits. This study reports
raw readings only.

## Stop condition

Six new fits, one locked panel, one read per model, one report and
one independent review. No refit, no rerun and no change of recipe or
line after the first new fit starts. The proposed 500-page release set
stays sealed.

## Known limits

The word forms come from the lists that built the training data, so
half of them are familiar to every fit and the other half share their
style. The pages come from the generator family that made the
training lines, in four type styles. Synthetic captures. Six seeds.
Passing here says nothing about real scans, other typefaces or
handwriting.
