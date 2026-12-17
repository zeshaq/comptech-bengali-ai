# Study 78 printed development panel

This panel tests segmentation and recognition of prelocated, printed
bands. The words and prices are synthetic. The pages are exact stacks
of those bands. They cannot measure page detection, reading order
discovery or accuracy on real documents.

## Plan before foreground measurement

Use a new deterministic source order, lexicon draw, placements, paper
and spacing seeds under `receipt-panel-78.1`. Keep the study 59 renderer,
script families, font files, raster geometry and paired spacing contrasts.
The complete source plan SHA-256 is
`530963964346afbbbbad2aa42012de8ce5beb57cad6604248417ab575c5da3b6`.

- Cross four typefaces, four sizes (23, 29, 35, 41), four paper styles
  and four digit scripts (Bengali, ASCII, alternating, block) once.
  These 256 sources are the independent resampling units.
- Each source has four ordinary phrases (Bengali, English, mixed, amount)
  in compact, middle, narrow and uneven spacing. It also has one target
  phrase crossing compact or tracked pitch with one code or two, plus
  one unlettered control. Half the controls are ruled.
- The same target digits and flanking words are used in all four target
  images. Splitting a code redistributes the space between digits while
  keeping the total width fixed at each pitch. There are 128 leading-zero
  sources and 32 with numerically identical halves. The insertion slot
  varies. The segmentation intended for printed numbers may be ambiguous
  to a human. The labels describe this generator's conventions.
- Score 5,376 unique bands with 21,504 word instances. Cross the four
  ordinary spacing settings with the four target settings to make
  4,096 pages with 86,016 placed words. Each positive band appears four
  times, each control sixteen. Reuse within a group gives correlated
  observations. Keep all sources and all failures.

## Independence and limitations

The digest of the canonical map of 98 opaque inventories is
`9174b49ab0daee5c67d1afeba90783f743cfdb714a8d51fc1b0bd664a344792e`.
Read only these checksum lists from earlier data. Start with study 59's
guards and add both its training and development inventories, the grid
62 lists and typeface 63 development and both training sets. The study
52 alias list identifies groups. Check those separately from values.

Treat each decimal sequence as ASCII digits. Require SHA-256 first
bytes 128 through 159 on both literal and stripped forms. Reject
previous values and zero-padded aliases through 24 digits, including
each code half, the joined code and decimal subsequences of prices
and stock IDs. Check spelling variants and punctuation-free, case-folded
families. All 768 compound families and all 1,536 full labels are fresh.
The 62 ordinary heading, item and modifier families are intentionally
shared with study 59 development. Exact label exclusions do not rule
out reuse of short phrases, components or templates.

Compare full PNG hashes and dimensioned grayscale pixel hashes wherever
available. For an exact blank or ruled collision, take the next unused
canvas size in the same shuffled range before drawing any glyphs. This
occurred twice. Reject positive image collisions. Check the seven study
59 training and development inventories again separately. No model
feedback or foreground success controls membership.

For future audits store two more fingerprints on positive bands only.
Subtract the exact synthetic paper, mark nonzero support, trim empty
margins, then hash the binary bytes with dimensions. Also hash after
removing all empty columns. This last fingerprint must agree across
the four views of each source phrase and differ across phrases.
Earlier inventories lack comparable ink-only fingerprints. Some also
lack pixel or family hashes. Study 63 normalized single-field crops
are a different representation. These checks cannot exclude every
visual or semantic overlap with prior material.

## Private reproduction

From the repository root on the workstation, use system Python 3.12.3,
Pillow 10.2.0 with RAQM and NumPy 2.5.5. The receipt records library
versions and the rendering and foreground sources. The first build
requires a new destination outside Git, in an owner-only directory.

```sh
umask 077
lab="$HOME/bengali-lab-1217"
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
python3 -B -m unittest eval.print_panel78_test eval.print_spacing59_test eval.print_spacing59_metrics_test
python3 -B -m eval.print_panel78 "$lab" "$lab/panel78-dev"
python3 -B -m eval.print_panel78 "$lab" "$lab/panel78-dev" --verify
```

Replay regenerates and checks every file without rewriting it. Keep all
references, pages, sources, fingerprints and the receipt on the workstation.
Only `inputs/` contains blind grayscale PNGs and the five-key manifest.
The inference path receives neither page assignments nor target positions.
Count all candidate gaps with the fixed `RobustLine` on those pixels.
The caller must bind the new manifest and gap count before observation.
Use `eval.print_panel78.load(root, pin)` with the independently recorded
SHA-256 of `summary.json` for study 59's group and page interface.

## Frozen input receipt

The stage at generator commit `fab5b9e` has 103,773 candidate gaps,
at most 51 per band, with 16,384 reference boundaries. The fixed
foreground detector found signal on every positive band and on zero
controls. An independent reconstruction and study 59's placement
checker each verified every page and all 86,016 word placements.
Replay with a different Python hash seed matched every staged byte.
Boundary decisions and recognition remain separate measurements.

The stored images yielded 5,120 distinct nonempty ink fingerprints and
1,280 after removing empty columns. An independent count recovered
1,120 distinct decimal sequences including both halves and unions.
Their 39,488 padded spellings across the two digit scripts had no
matches in the prior word, label, decimal or alias lists. All seven
study 59 training intersections were empty. The only direct study 59
development intersections were the expected 62 lexical families and
143 spelling variants.

| Private aggregate | SHA-256 |
| --- | --- |
| `summary.json` | `24f9c73c60e0dfa7c62a1fe62e000f1828ac65195433eb45bed9801a283e324b` |
| `inputs/manifest.jsonl` | `fc086e95aa8f96e2183a962667c0ac7ea0911294d734590f91684d9edfdc1a97` |
| `manifest.jsonl` | `98cd08dba0146de2a97527f116da448a310420bea70434d10df7f393d7d33d60` |
| `pages.jsonl` | `3d1d36718fd562c309c952a06dcc9764fe526111fa1b2cf55a094aca36546398` |
| `inventories.json` | `381cb3bb9465b7f8f59e294b821166967af032c93dbc218e85c39ee64548399b` |
