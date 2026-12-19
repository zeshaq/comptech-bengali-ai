# C116 protocol · do same-shape capitals in training remove the blur fits' case errors?

Written on 19 December 2026 before any new model was fitted and
before any page of this panel was rendered or read. This is a
development measurement. It cannot qualify a model and is not the
proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Sharp 113](SHARP113.md) met all three of its lines, and the one cost
it left is specific: on its sharp arms the blur fits had 3 to 19
case-only errors each against the controls' none to seven, and 59 of
the 174 words they lost were wrong only in letter case. In 54 of
those the capital and small shapes of the letter match — a small `x`
read as a capital 33 times in one word, and a capital `S` or `O` read
as small 21 times. The other five were `H`, `h` and `j`.

Do more examples of same-shape capitals and small letters in training
remove those case errors, without losing the blur gain and without
losing sharp reading?

## What was looked at before writing this

The Sharp 113 report, its protocol and its private word listing; the
training code the fits came from — `finetune/printed_words/vocabulary.py`,
`train_blur111.py` and `train_sharp113.py`. No page of this panel
existed and no model was fitted. The case mechanism is in the code:
`vocabulary.py` renders an English word as lower case, title case or
upper case with probability 7, 2 and 1, and only for English words, so
the reader sees a capital about one time in ten and a title case about
one time in five. Bengali words carry no case. A reader trained on
that mix is biased toward the small case, and the letters whose capital
and small shapes match are the ones it flips.

## The training change, fixed before any fit

The training stages are rebuilt so that English words carry capitals
more often, and the same-shape letters are over-represented in those
capital forms:

* The capital-bearing forms — title case and upper case — together
  make up at least half of the English words, where they were three
  times in ten.
* Within the capital forms, the same-shape letters are drawn at least
  as often as any other letter. The same-shape set is the Latin
  letters whose capital and small shapes match in the four type
  styles, and it contains at least `x`, `S` and `O`, the letters the
  Sharp 113 errors fell on. The implementation fixes the exact set
  from the typeface grid and records it; it is not chosen by any
  result.
* The small letters of the same-shape set are kept at their natural
  rate, so the reader sees both cases of each letter, not only the
  capital.

The two recipes are unchanged: the `control` and `blur` arms of the
Blur 111 stages, the same trainer and settings
(`epochs=20`, `boundary_epochs=6`, `batch=192`, `lr=.0015`,
`extension="syllables"`), through a wrapper that only rebuilds the
stages and adds the seeds. The last epoch is the model.

## Fits

Six fits and the frozen reader, for three new seeds. The six are the
`control` and `blur` recipes on the rebuilt stages, one pair per
seed. The frozen reader is `syllable-27`, unchanged. No fit is chosen
by any result. After the last fit a model lock lists all six by
SHA-256 with their final development counts. The lock is fixed before
any page is read. The rebuilt stages are listed by SHA-256 in the
lock too, so a fit can be traced to the data that made it.

## Test panel, fixed before the new fits

| Item | Choice |
| --- | --- |
| Reader | The pinned Reader revision of [Pages 104](PAGES104-PROTOCOL.md). |
| Pages | New pages from the Pages 104 layout families and typeface grid, from a new seed, carrying English words drawn so the same-shape capitals and small letters are well represented — the panel must be able to measure case on those letters. Numeric tokens as in Pages 104, one digit script. |
| Ordinary words | Drawn from the reader's training word lists as in Sharp 113, with the same-shape letters over-represented in the capital forms so the case measurement has enough occurrences. |
| Arms | `png`, `jpeg48` and `noise`, the three sharp arms of Blur 111, for the case and sharp-reading measurement; `blur095`, a 0.95-pixel Gaussian blur, for the gain. New noise seeds. |
| Models | The frozen `syllable-27` through its unchanged observer, and the six fits through the same observer code pointed at a listed fit. Reads of the same blind crops. |
| Order | The panel is staged and locked before the first new fit starts. Each model reads it once. |

## Reading the result, fixed in advance

Each augmented fit is compared with the control fit of its own seed
on the new stages, and the sharp arms are also read against the frozen
reader and the Sharp 113 fits as reference.

1. **Case errors.** Summed over the three seeds, the augmented blur
   fits have no more case-only errors on the same-shape letters than
   their controls, and fewer than the Sharp 113 blur fits showed (3 to
   19 each on the sharp arms). A case-only error is a word read wrong
   only in the case of a letter, counted as in Sharp 113.
2. **The blur gain is kept.** In at least two of the three seeds the
   augmented blur fit has at most half as many `blur095` pages with a
   numeric error as its control, as in Sharp 113.
3. **Sharp reading is not lost.** Summed over the three seeds, the
   augmented fits read no fewer sharp numeric words than the Sharp 113
   controls, and at most 0.25% fewer sharp ordinary words, the same
   margin Sharp 113 fixed.

The augmentation is worth keeping only if all three lines hold. If the
case errors fall but the gain or sharp reading is lost, the frozen
reader stays and the report says which line failed. No fit from this
study is released or proposed to Reader.

## Counts, reported for every model

1. On the sharp arms: ordinary words exact and in position, split into
   held-out and seen forms, numeric words exact, complete pages, pages
   with a numeric error, and words wrong only in letter case — the
   last split by the same-shape letters and by the other letters.
2. On `blur095`: the same counts.
3. For each augmented blur fit against its control, and each fit
   against the frozen reader and the Sharp 113 fits: words, numbers,
   case-only errors and pages that both read, that the second lost and
   that it gained.
4. Each fit's final development count.
5. The three lines with their counts for each seed.

Confidence scores are not calibrated for the fits. This study reports
raw readings only.

## Stop condition

Six new fits, one locked panel, one read per model, one report and one
independent review. No refit, no rerun and no change of recipe, stage
or line after the first new fit starts. The proposed 500-page release
set stays sealed.

## Known limits

The case mechanism is a property of the English-word rendering; if the
errors are really about a few letterforms rather than the case mix,
more capital examples will not fix them, and the report will show it.
The pages come from the generator family that made the training lines,
in four type styles. Synthetic captures. Three seeds. Passing here says
nothing about real scans, other typefaces or handwriting, and nothing
about whether the case errors matter to Reader's callers — that is the
owner's question (O-04) and the phase 4 decision (D-01).