# Remove a layout cue before comparing receipt decoders

**Only revision B enters inference.** The original [Guard 64](LINE-GUARD.md)
layout had an unintended cue. Its first and second template slots can be
reconstructed by looking at the sequence of field types and the positions of
the shop heading and note. For each field 112 of 120 unique answers fell
in the first slot, despite perfect balance at each physical line number.
An independent review caught this after the first tokenizer check and
before any model generation. Withhold the first candidate, its private
input lock and all its prompt hashes. Do not combine the two panels.

Use the same invented lines, roles, source groups and edits. Keep each
two-line field pair in the same two positions but independently choose
which of its two lines uses which position, consistently through its
four-page group. No answer or output from a selector enters this choice.
Flip entire lines, preserving literals, punctuation and styles. Keep the
exact position, value, date, script, proximity and reversal checks from
the first design. This is a balanced assignment across groups. Individual
swaps depend on one another under the following constraints.

The 60 octal digits below follow the frozen source generator's group
order. The bits 4, 2, 1 exchange the identifier, amount and date lines
respectively. This table is one feasible solution of the binary
assignment constraints. All checks are integer counts. There is no
optimizer or extra runtime dependency in the generator.

```text
065335427412702515262471631426514316760170073407253430560356
```

* Use each of the eight assignments seven or eight times. Use each pair
  of bits in each state 15 times. For every field flip exactly two of
  four groups within each target and edit.
* Flip exactly 15 groups with adjacent candidates and 15 with separated
  candidates for each field. Retain 15 unique answers per line and
  60 unique answers per template slot per field. Within each distance
  stratum require 30 unique answers in each template slot.
* Verify all 240 reference pages again after moving the lines. Compare
  free with constrained generation using the [original measurement
  plan](LINE-GUARD-RUN.md), on a fresh stage and fresh token and source
  locks. The revision changes the planned directory suffix from 64 to
  64b. The original 480 distinct prompted inputs and 960 scheduled
  requests per model must be reconstructed on the new layouts.

This removes the observed marginal preference for the first template
slot. It cannot guarantee absence of every higher-order cue in 60
invented groups. Reuse of unrelated distractors, the restricted
component amounts and label conventions still limit transfer. The two
types of note differ in the proportions of ambiguity reasons. Do not
interpret note differences as a causal effect.
