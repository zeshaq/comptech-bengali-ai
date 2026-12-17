# Second alphanumeric supplement with wider exclusion checks

## Decision before generation

Freeze the original [paired training supplement](../finetune/printed_words/ALPHA-TRAIN.md)
and [field development panel](ALPHA-FIELDS.md) unchanged. Their direct
checks compared literal and zero-stripped keys against opaque lists.
Some older lists contain **literal keys only**. A new sequence can
match the decimal family of a longer, zero-prefixed historical sequence
without either new key appearing in those lists.

Before inference, a separate check of additional zero-prefixed forms
found two such matches among 12,288 training groups, both after
omitting the letter. It found 22 among 1,248 development groups, all
after omitting four letters. No complete letter-bearing word match
follows from these numeric aliases. The original direct exclusions
still passed. Change the exclusion rule before any model selection
and create new stages under new identities. Do not edit or overwrite
either original stage.

## Fixed replacement design

* Keep the original training assignment of 12,288 paired number and
  single-letter tasks. Preserve typography, role, letter, length,
  script assignment, repeated-digit constraints, paired background,
  normalization, worst-shrink checks, target format and schedule.
  Draw fresh values from independent deterministic random streams.
* Repeat the development design with entirely fresh data, including
  letter-only controls. Keep 1,248 code groups with zero, one, two
  and four letters plus 312 letter-only matched pairs. Keep the same
  faces, layouts, edit and balance constraints, natural-run rendering,
  primary measures, grouped comparisons and scoring rules. Freeze
  both stages before inference. Neither generator reads model results.
* Preserve the bands for both literal and stripped decimal keys,
  64–95 for training and 128–159 for development. Hash ASCII decimal
  characters in order, omitting letters. For each stripped value check
  every possible left-zero count through a total of 24 digits against
  the prior numeric inventories. Compare plain ASCII and Bengali
  digit spellings with direct word and label digests as well. Continue
  excluding full labels, case and script variants, normalized
  families and source PNGs. A rejection redraws the value under the
  same design constraints. Do not use a spelling or family twice.
* Both stages check the 30 original tracking guards, the four earlier
  paired training inventories, the four tracking development inventories
  and eight additional lists from the original field development set
  and tracking training. This gives 46 pinned opaque lists. Development
  additionally checks the four newly generated training lists by the
  new pinned summary. Use no prior raw examples and only the opaque
  inventories for overlap checks. Keep the prior inputs intact.
* Verify the new stages separately by recomputing value families and
  expanded guards, label and image digests, normalized pixels and
  tensor shapes. Require every training and development group and
  no matching exposed keys. The check covers named inventories and
  the specified length bound. Hidden strings with other leading zeros,
  unlisted formatting and incomplete historical value inventories
  remain limitations. The earlier reserved numeric domain starts
  at first byte 192, which excludes direct collisions with the new
  literal and stripped keys. Hash bands alone cannot establish that
  every possible padded historical spelling is absent.
* Keep training, calibration and recognition independent of this
  generation. Any comparison of the two matched new arms measures
  the effect of replacing a digit with a letter and its visual and
  target-frequency consequences. Readers and scoring remain separate
  from production and service decisions.
