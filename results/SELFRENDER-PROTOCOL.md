# Self-rendering probe protocol · does redrawing a number reveal a silent error?

Written on 20 December 2026 before any reading was compared with its
pixels. This is a development feasibility probe. It cannot qualify a
rule and is not the proposed [pilot test](../docs/ACCEPTANCE.md).

## Question

[Pages 106](PAGES106.md) left 18 silent numeric errors in the original
arm and 19 in the JPEG copy: wrong readings written in one digit script
with no letter. [No field format catches them](SILENTNUM.md). If the
emitted text and its close alternatives are drawn and compared with the
stored line crop, does a wrong reading lose to an alternative while a
correct one does not?

## What was known before writing this

The Pages 106 and silent-numeric reports, including which kinds of token
the silent errors are, and a preliminary glyph comparison made without
the panel: ০ and 0 differ by about 0.10 of their ink and ৪ and 8 by about
0.08, against 0.38 to 0.43 for different digits. No panel pixel had been
compared with a rendering.

## Method, fixed

* Reuse the locked Pages 106 stage, the frozen observations and the
  locked score. No model runs. The alignment is rebuilt by
  `eval/silentnum.py`, which refuses to continue unless it reproduces
  the locked token counts.
* For each located numeric reading, take its ink from the stored crop.
  Draw a text in each allowed Noto face, weight and script font at each
  size from 12 to 48 whose width is within 15% of the ink's, and try
  offsets of up to one pixel. The cost is the smallest squared pixel
  difference divided by the squared ink of the crop.
* Alternatives change one character to the same digit in the other
  script or to a member of its shape group: `0 ০ O`, `8 ৪ B`, `5 S`,
  `1 I`, `2 Z`, `9 ৭ ১`. Take the best change, repeat up to eight times
  and stop when no change lowers the cost.
* The margin is the reading's cost minus the final cost. A reading is
  referred when its margin is above a threshold.
* The rule sees the reading and the crop. It never sees the reference.

Two conditions:

* **Open** · both typeface families, including the one the page uses.
* **Withheld** · only the family the page does not use. Real documents
  will rarely be set in a font we hold, so this is the condition that
  speaks to them.

## Lines, fixed

The threshold is chosen on this same panel to catch the most silent
errors while referring at most 5% of correct numeric words: 18 of 360 in
the original, 17 of 359 in the copy. That favours the rule, so a failure
is strong evidence and a pass is not a validation. A condition passes
when it catches at least 14 of 18 in the original **and** at least 15 of
19 in the copy.

| Open | Withheld | Decision |
| --- | --- | --- |
| fails | either | Stop. The pixels do not separate them, even with the exact font. |
| passes | fails | Stop. The signal depends on holding the page's font. |
| passes | passes | Propose a full study on a new panel with its threshold fixed in advance. |

One run. No new character groups, sizes or thresholds after the result.
