# Pages 105 protocol · harder numeric tokens on the Pages 104 layouts

Written on 19 December 2026 before any page was rendered or read.
This is a development comparison. It cannot qualify a model and is not
the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 104](PAGES104.md) read all 408 numeric words exactly on four new
layouts, with one digit script per token and no letters. On the same
pages, how many numeric words stay exact and in position when a token
switches digit script or a code contains letters?

## Fixed before inference

| Item | Choice |
| --- | --- |
| Reader, model, arms | Unchanged from the [Pages 104 protocol](PAGES104-PROTOCOL.md): the same pinned Reader revision, the frozen `syllable-27` scratch reader, the lossless `png` original and one upright `jpeg` copy at quality 78. |
| Pages | The 48 Pages 104 designs with the same layouts, typefaces, sizes, positions and ordinary words. Only numeric tokens change. A changed token can shift the words after it on its row. |
| Control tokens | The Bengali-digit identifier, the ASCII amount and the date keep their Pages 104 text. Label `single`. |
| Switch inside a run | The ASCII identifier and the Bengali amount change digit script once between two adjacent digits. Either side may be the changed one. Label `switch_in_run`. |
| Switch at a mark | The punctuated code keeps one script on each side of its `-` or `/`, and the two sides differ. Label `switch_at_mark`. |
| One letter | The first code of the adjacent pair is written in ASCII digits with one digit replaced by a capital letter. Label `one_letter`. |
| Several letters | The second code of the pair is written in ASCII digits with two or three digits replaced by capital letters, leaving at least two digits. Label `letters`. |
| Letters | `ACEFHKMNPRTUWXY` only. Letters commonly confused with digits, such as `O`, `I`, `S`, `B` and `Z`, are excluded so that a miss is not a known lookalike. |
| Extra ledger tokens | The two extra identifiers or amounts on each ledger page follow the rule for their kind and script. |
| Freeze | As in Pages 104. A new stage, a new lock and one read of the blind crops. |

The label of a reference word is computed from its text alone, before
any reading. All numeric tokens on a page stay distinct.

## Counts, reported separately for each arm

All Pages 104 counts with the same denominators and definitions: words
exact and in position, complete pages, silent numeric errors by cause,
referrals fixed at zero, withheld pages, and every count by layout.

For each token label also report the reference words and how many were
exact, located with only the digit script changed, located with other
wrong text, and not located. Report extra numeric words emitted. Report
the paired change from `png` to `jpeg` for each label as gained and lost.

Compare the `single` label and the ordinary words with their Pages 104
results on the same pages. A change there would show that a harder
token disturbs its neighbours.

## Stop condition

One staged panel, one read on one reserved L40S, one aggregate report
and one independent review. No rerun and no token rule change after the
lock. Follow-up ideas go to a separate request. The proposed 500-page
release set stays sealed.

## Known limits

Invented pages with pinned typefaces and clean rasters. One switch per
token and capital letters only. The reader's ordinary-word errors on
these pages are already known from Pages 104. The pages reuse a panel
that has been read once. No model, threshold or rule was changed in
response to that read. The offline harness produces no caller-visible
notice, so referrals say nothing about review volume.
