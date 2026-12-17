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

## Frozen replacement stages

Commit `26c2a4c` fixed the replacement plan before generation.
The [shared exclusions](../eval/alpha2_guards.py) combine all the
historical pins. The [training wrapper](../finetune/printed_words/alpha2_train.py)
retains the original grid and output array names. The
[development wrapper](../eval/alpha2_fields.py) uses new values and
the original scoring functions. Use source revision `cc22285` and
the environment specified in the original protocols above. Only
workstation-side generators need the older opaque lists. Reproduction
requires fresh output directories. Verification reads an existing stage.

```sh
umask 077
L="$HOME/bengali-lab-1217"
T=1ca8a2d148e6b075f78ac46c8a69a5dd18b9c89cdcfcc6d0ed1bbb74413e82ce
D=d5a27003bc145fcc0c6f203a176840167344465f141718fe49e56df6f7fa06a8
python3 -B -m unittest eval.test_alpha2 eval.test_alpha_fields
python3 -B finetune/printed_words/alpha2_train.py "$L/alpha54b-train" --lab "$L"
python3 -B eval/alpha2_fields.py "$L/alpha54b-dev" --lab "$L" --train-pin "$T"
python3 -B eval/alpha2_fields.py "$L/alpha54b-dev" --lab "$L" --train-pin "$T" --verify "$D"
```

Use `printed-alpha-2` for training and `alpha-fields-2` for development.
Check all training array hashes against the pinned summary. For
development use only the blind `inputs/` directory for inference.
The local verifier accepts `verify(root, pin, lab, train_pin)`.
The `groups`, `vectors`, `paired_vectors` and `score` interfaces have
the same meanings as in [the original protocol](ALPHA-FIELDS.md).

The 46 historical lists contained 84,272 distinct numeric hashes.
The new stage kept all 12,288 pairs, the original balanced letters
and all 110,589 target characters per arm. No additional training
redraws were necessary after ordinary exclusions. The extra rule
rejected 16 candidate values across 15 development groups. Redraws
kept slot choices, script masks, assigned letters, leading-zero
status and required repeated digits. The final 5,616 images retain
all 1,248 code groups and 312 letter-only pairs.

A separate CPU replay verified every rendered training pair,
source pixel change, normalized crop, CTC target and frame count.
An independent pass checked 411,654 decimal spellings in training
and 78,240 in development, including all permitted leading-zero
counts, without a match to the available historical inventories.
Development also had no such overlap with the new training keys.
All 30,192 normalized training and development crops were distinct.
The 46 original guard files and four new training inventories stay
on the workstation. This check makes no claim about hidden inputs.

| Coverage | Training fields | Development fields |
| --- | ---: | ---: |
| Distinct labels | 24,576 | 5,616 |
| Distinct numeric families | 24,576 | 4,992 |
| Literal and stripped numeric keys | 30,720 | 5,760 |
| Digit sequences with leading zero | 6,144 | 768 |

The training frame count changes in 7,319 pairs. At maximum shrink,
minimum spare CTC steps are 23 for numbers and 16 for edited codes.
The 248-pixel width cap compressed 1,170 numeric and 594 edited
training fields. On development fields, the counts for zero, one,
two and four letters were 698, 564, 471 and 390 of 1,248 each.
The letter-only controls had 16 and 17 of 312 each. These geometric
differences limit comparisons across views. Compare the two models
on identical fields within each view.

| Artifact | SHA-256 |
| --- | --- |
| Historical pin map | `940d4c69f84ce997c4fb22a1636edc09bb18ccbc1268204124fdac5a5551798e` |
| Training summary | `1ca8a2d148e6b075f78ac46c8a69a5dd18b9c89cdcfcc6d0ed1bbb74413e82ce` |
| Training pair order | `8f26ae81f7b03f9c47e803213bfcbabe39a6c69212fb3dfcbe42ea9745757785` |
| Training numeric keys | `451aed8a43d9f538931d502365b71861eaaf226f0ea23af8779a29c6c8f63b7a` |
| Development summary | `d5a27003bc145fcc0c6f203a176840167344465f141718fe49e56df6f7fa06a8` |
| Blind inputs | `74c9123a12bdfc5861d49a3433d6b7e6e2bed2e931dacddf2f22d71ef481c0e6` |
| Development ledger | `b089bdd4b4d629ad09b70faf9bf8ba1a64ba6e11b799c43789914e9cc6d261d9` |
| Development numeric keys | `8fa4f84c80b9da7378ae1f58c436a1f37c1a4beea37dbf872de2a71ec3284961` |
