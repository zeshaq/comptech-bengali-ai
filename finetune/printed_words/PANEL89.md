# Printed development panel for the partition experiment

The [partition experiment](PARTITION89.md) compares word boundaries
and readings on prelocated printed bands. These synthetic images use the
[study 59 renderer](../../eval/print_spacing59.py). All page maps are
vertical stacks of supplied bands. They cannot measure page detection,
line localization or reading order discovery on a new document.

## Paired design

The [generator](../../eval/print_panel89.py) fixes all text, spacing
seeds, locations and canvases under `receipt-panel-89.1` before
foreground measurement. Cross four Noto Sans or Serif faces including
bold, four sizes (23, 29, 35 and 41 pixels), four paper and contrast
conditions (strong, faint, noise and rule) and four digit script
patterns (Bengali, ASCII, alternating and block). Each of the 256
combinations defines one source group for paired resampling.

* Each group has four ordinary phrases (Bengali, English, mixed and
  amount) in compact, middle, narrow and uneven spacing. Each of the
  four phrases can have a compound name. The mixed phrase can also
  have a stock identifier. Across the 32 possible combinations of
  these five choices there are eight groups apiece. The four ordinary
  phrases thus contain 13, 14, 15, 16, 17 or 18 words in respectively
  8, 40, 80, 80, 40 or 8 groups. There are 128 integer, 128 price and
  128 stock identifier sources before spacing replication.
* The target phrase has four surrounding words. Insert one code or
  two adjacent codes at each of two character pitches. The five
  possible insertion positions occur in 51, 51, 52, 51 and 51 groups.
  Position counts differ by at most one within each nonempty combination
  of script, leading-zero status and repeated-half status. Pooling scripts
  can increase the spread to two. Exactly 128 groups have a leading zero
  and 32 repeat the same decimal sequence in both halves. Within
  each pitch, the single and paired renderings preserve every digit
  and the total width. Redistributing spacing can leave the intended
  boundary ambiguous even to a human.
* Each group has a control with no lettering. Half have a rule.
  Every positive band occurs in four page maps, and each control
  occurs in sixteen. Keep all repeated placements within their
  original source group.

| Population | Count |
| --- | ---: |
| Ordinary bands | 4,096 |
| One-code bands | 512 |
| Two-code bands | 512 |
| Controls | 256 |
| All distinct bands | 5,376 |
| Word instances before page reuse | 21,504 |
| Reference spaces before page reuse | 16,384 |
| Six-band page maps | 4,096 |
| Word placements | 86,016 |

## Independence checks

Use only sorted SHA-256 lists to check historical overlap. Extend the
[98 study 78 lists](PANEL78.md) with nine lists each from studies 78
and 83, ten from study 86 development and eleven from study 86
training. The ordered JSON mapping of these 137 files to digests
has SHA-256
`e4a2dc5941326d0cd6ed9fc3eaff11d7945d205c2097b8dbbed0e7b9e6acb05f`.
No earlier images, source plans, predictions or references enter
generation. Of the ordinary vocabulary, only reusable headings,
modifiers and items have an exception. All 768 compound families
and 1,536 complete labels are fresh. The study 59 and 78 development
intersections contain the same 62 reusable families and 143 variant
spellings. All study 59 training, study 83 and both study 86
intersections are empty.

Check literal and zero-stripped decimal sequences in the development
range, with first SHA-256 byte from 128 to 159. Include both halves
and the union, even for a single printed code. Check leading-zero
aliases to 24 digits, script variants, full labels and case-folded
families. The 1,120 distinct decimal values yield 19,744 possible
zero-padded ASCII sequences. A separate enumeration checked all 39,488
spellings in the two scripts against prior values, aliases, labels and
words, with zero matches. Stored inventories also include complete
PNG and dimensioned pixel hashes. One proposed blank control matched
an earlier image and took the next unused size before text rendering.
No foreground observation was used to accept or reject a group.

Subtracting the exact background gives 5,120 distinct binary ink
patterns after trimming. Removing all empty columns yields 1,280
patterns, one per phrase across its four renderings. The original
study 86 estimator found an uncut crop on 3,840 positive bands and
128 ruled controls, with 3,841 distinct normalized crop hashes.
This last comparison covers whole bands with detectable signal.
It cannot exclude all repeated glyphs, words, templates or visual
similarities across studies. Earlier inventories have differing
coverage. The robust foreground used for actual observation found
signal on every positive band and no control. It yielded 104,010
candidate gaps, with a maximum of 49 per band.

## Private reproduction

From the repository root, use the workstation image environment with
Python 3.12.3, Pillow 10.2.0, RAQM 0.10.1, FreeType 2.13.2, HarfBuzz
8.3.0 and NumPy 2.5.5. The first build needs a new owner-only
destination outside Git. Replay checks each byte without changing
the stage. A dry build with Python hash seed 6021 and replay with
seed 1937 matched byte for byte. The study 59 placement verifier
checked all 4,096 page maps and 86,016 word placements.

```sh
umask 077
lab="$HOME/bengali-lab-1217"
export PYTHONPATH="/usr/lib/python3/dist-packages:$HOME/comptech-document-reader/.benchmark-env/lib/python3.12/site-packages"
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest eval.test_print_panel89 eval.print_panel78_test \
  eval.print_spacing59_test eval.print_spacing59_metrics_test
python3 -B -m eval.print_panel89 "$lab" "$lab/panel89-dev"
python3 -B -m eval.print_panel89 "$lab" "$lab/panel89-dev" --verify
```

Use `eval.print_panel89.load(root, pin)` with the externally recorded
summary digest on the workstation. Keep all references, page links,
source records and inventories local. Only `inputs/` contains the
anonymous five-field manifest and grayscale PNGs for observation.

| Frozen artifact | SHA-256 |
| --- | --- |
| Generator | `22a3f23140c1196cdf138bd1eb398f3d77a808ead035b856a9291640606533e6` |
| `sources.jsonl` | `979d5f1ca333ebaa8ed205662305b80bcd33349d607afa6458cbf6ac5f664fa7` |
| `summary.json` | `7bf7018494e97bbc3dc229344f1d09ae2e71119962faab3b2d8c8657924a0501` |
| `inputs/manifest.jsonl` | `4c988aaaccfdf0105d1b242f8e38a6b4963958eb1d3581204f0945044080eee0` |
| `manifest.jsonl` | `99a2a3efdd0bb68c9f5697dfa3d3082038a4365553f3575cf475ea2e424a2a9d` |
| `pages.jsonl` | `bcf9adc056c6a07ee1a92059a2115f691ed67fecb1e163099edd15ee5dacc3b2` |
| `inventories.json` | `1b38c53210e8fd95b844eaf0408a55cabf99a940e486a6b5b5f28a4374b37ae7` |
