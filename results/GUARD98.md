# Narrower handwriting crops kept coverage but lost conjuncts

**Keep the detector's original rectangles for comparison.** On
31 fully linked scans, the width rule added seven grapheme edits,
from 1,133 to 1,140. That is **+0.036 percentage points**, with an
eight-folder paired 95% interval of **−0.467 to +0.227**. It improved
13 pages, tied on three and worsened 15. No page was fully correct.
On the 702 linked lines, Guard gained seven net complete readings
and two exact digit sequences while losing **14 correct conjuncts**.
The result failed two of ten [requirements](../finetune/hand_lines/GUARD98.md).

The [earlier training replay](GUARD97.md) saved 53 grapheme edits.
Here, all eight folders were excluded from fitting the text reader,
detector and margin models. They had already been used in diagnostics.
These are BN-HTRd v4 training pages from Md Ataur Rahman et al.
under CC BY 4.0. See [source and changes](../finetune/hand_lines/DATA.md)
and the [earlier detector comparison](HAND74.md). We used the existing
grayscale images and proposals. No new training or user scans entered
this comparison. The result does not measure release performance.

## What changed

Base takes every detector rectangle. Learned applies corrections
from three frozen edge models. Guard accepts a supported correction
only when Base is unsupported or the new padded width fits the same
or a lower width class. It kept 688 corrected boxes and 17 originals.
The 33 pages have 706 annotated rectangles and 705 detector proposals.
Four annotations have no linked text. They contribute only to geometry.

| Rule | Matched | Missed | Extra | Ordered pages | Linked hits | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 701 | 5 | 4 | 28 | 697 | 0.88005 |
| Learned | 702 | 4 | 3 | 29 | 698 | 0.87980 |
| Guard | 702 | 4 | 3 | 29 | 698 | 0.88000 |

Polygon assignment at IoU ≥ 0.50 used no text. Both corrected layouts
gained the same match on one page, lost none and reassigned none.
All three matched the four unlinked annotations. There were no order
inversions or unsupported crops. The complete pages include 667
references and 666 detected lines. All four Base extras and all three
extras under each correction gave nonempty readings with the prior.

### Width, padding and work

Original pixels are the horizontal span of each crop before resizing.
Natural width is that span scaled to height 48 and rounded before
adding borders. The table sums 705 widths in each column. Padded
width includes actual margins and padding to the selected class.
The last column counts columns if every last batch were filled to 32.

| Rule | Original pixels | Natural width | Padded width | Batches | Full batches in columns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 949,418 | 401,573 | 509,952 | 25 | 598,016 |
| Learned | 951,926 | 403,443 | 512,256 | 24 | 573,440 |
| Guard | 951,712 | 403,072 | 507,904 | 25 | 598,016 |

Learned moved five crops from width 512 to 768 and twelve from 768
to 1,024. Guard blocked these increases. Both methods moved four
crops down from 768 to 512 and another four from 1,024 to 768. Guard
therefore gained four supported observations at each of the two
smaller ceilings and lost none at any ceiling. Width 1,024 supports
703 proposals and 1,280 and 1,536 each support all 705. Guard saves
0.40% in padded columns relative to Base. With full batches it saves
nothing. Learned would use one fewer batch. These are workload counts.
We actually read the union of all supported raster images.

## Recognition

On the 31 complete pages we joined all outputs in detector order
with a single space. The line scores cover all 33 pages, including
the two with incomplete references. A missing match receives empty
text. Pages and lines therefore have different populations and error
counts. Exact permits the original normalization. Literal compares
the unedited strings. Digits require the right sequence and script.
Value preserves leading zeroes while ignoring script. Invented means
a new digit sequence where there were no digits. Empty includes
missed lines and empty returned strings.

| Set | Cases | Graphemes | Words | Code points | Conjuncts | With digits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pages | 31 | 19,677 | 4,799 | 30,669 | 1,423 | 28 |
| All lines | 702 | 19,953 | 5,034 | 31,515 | 1,494 | 91 |
| Less familiar | 564 | 16,452 | 4,176 | 26,054 | 1,226 | 75 |

The original width-16 prefix search uses the four-gram fitted on
11,234 training lines. We also replayed it without the prior. For
each contrast the arrow points to the second method. Changes are
second minus first. Negative changes in errors favor the second.
Pairs of counts show gains / losses, including new / removed invented
digits. The intervals use the nearest ranks of all 8⁸ ordered draws
of folders with replacement, retaining each matched observation.

### Original character prior

| Set and rule | Grapheme edits | GER | Word edits | Code point edits | Exact | Literal | Conjuncts | Digits | Value | Invented | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pages, Base | 1,133 | 5.758% | 775 | 1,463 | 0 | 0 | 1,241 | 6 | 17 | 0 | 0 |
| Pages, Learned | 1,133 | 5.758% | 761 | 1,460 | 0 | 0 | 1,228 | 7 | 18 | 0 | 0 |
| Pages, Guard | 1,140 | 5.794% | 763 | 1,464 | 0 | 0 | 1,229 | 7 | 18 | 0 | 0 |
| All lines, Base | 1,566 | 7.848% | 918 | 2,126 | 251 | 241 | 1,282 | 57 | 75 | 1 | 6 |
| All lines, Learned | 1,562 | 7.828% | 904 | 2,110 | 258 | 250 | 1,267 | 59 | 77 | 1 | 4 |
| All lines, Guard | 1,569 | 7.863% | 906 | 2,114 | 258 | 250 | 1,268 | 59 | 77 | 1 | 4 |
| Less familiar, Base | 1,405 | 8.540% | 831 | 1,899 | 170 | 162 | 1,033 | 45 | 59 | 1 | 3 |
| Less familiar, Learned | 1,431 | 8.698% | 834 | 1,923 | 167 | 159 | 1,017 | 47 | 61 | 1 | 2 |
| Less familiar, Guard | 1,438 | 8.741% | 836 | 1,927 | 167 | 159 | 1,018 | 47 | 61 | 1 | 2 |

| Set and methods | Edit change | GER change in points | 95% limits | Fewer | Tied | More | Exact | Literal | Digits | Value | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pages, Base → Guard | 7 | +0.036 | −0.467 to +0.227 | 13 | 3 | 15 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| Pages, Base → Learned | 0 | 0 | −0.450 to +0.156 | 14 | 2 | 15 | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| Pages, Learned → Guard | 7 | +0.036 | −0.056 to +0.089 | 1 | 26 | 4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| All lines, Base → Guard | 3 | +0.015 | −0.490 to +0.223 | 104 | 497 | 101 | 36 / 29 | 37 / 28 | 2 / 0 | 2 / 0 | 0 / 0 |
| All lines, Base → Learned | -4 | −0.020 | −0.477 to +0.155 | 110 | 490 | 102 | 37 / 30 | 38 / 29 | 2 / 0 | 2 / 0 | 0 / 0 |
| All lines, Learned → Guard | 7 | +0.035 | −0.051 to +0.088 | 1 | 695 | 6 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| Less familiar, Base → Guard | 33 | +0.201 | −0.123 to +0.318 | 78 | 393 | 93 | 21 / 24 | 21 / 24 | 2 / 0 | 2 / 0 | 0 / 0 |
| Less familiar, Base → Learned | 26 | +0.158 | −0.113 to +0.283 | 84 | 386 | 94 | 22 / 25 | 22 / 25 | 2 / 0 | 2 / 0 | 0 / 0 |
| Less familiar, Learned → Guard | 7 | +0.043 | −0.068 to +0.099 | 1 | 557 | 6 | 1 / 1 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |

On the less familiar subset Guard added 33 grapheme edits
and lost three complete lines. The net seven additional exact
lines over the full roster came from 36 gains and 29 losses.
Guard and Learned disagreed on ten normalized line readings and
six normalized pages. Returning to the original box in the 17
wider cases cost seven page edits compared with Learned. The
unchanged-box comparison was identical between CPU and GPU.

### Search without the prior

| Set and rule | Grapheme edits | GER | Word edits | Code point edits | Exact | Literal | Conjuncts | Digits | Value | Invented | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pages, Base | 1,322 | 6.719% | 895 | 1,617 | 0 | 0 | 1,186 | 5 | 17 | 0 | 0 |
| Pages, Learned | 1,306 | 6.637% | 891 | 1,586 | 0 | 0 | 1,181 | 5 | 16 | 0 | 0 |
| Pages, Guard | 1,315 | 6.683% | 894 | 1,593 | 0 | 0 | 1,183 | 5 | 16 | 0 | 0 |
| All lines, Base | 1,767 | 8.856% | 1,046 | 2,291 | 214 | 43 | 1,222 | 57 | 77 | 3 | 6 |
| All lines, Learned | 1,746 | 8.751% | 1,040 | 2,249 | 221 | 53 | 1,218 | 58 | 77 | 4 | 4 |
| All lines, Guard | 1,755 | 8.796% | 1,043 | 2,256 | 219 | 52 | 1,220 | 58 | 77 | 4 | 4 |
| Less familiar, Base | 1,575 | 9.573% | 935 | 2,040 | 148 | 26 | 979 | 45 | 61 | 2 | 3 |
| Less familiar, Learned | 1,571 | 9.549% | 942 | 2,032 | 149 | 31 | 973 | 46 | 61 | 3 | 2 |
| Less familiar, Guard | 1,580 | 9.604% | 945 | 2,039 | 147 | 30 | 975 | 46 | 61 | 3 | 2 |

| Set and methods | Edit change | GER change in points | 95% limits | Fewer | Tied | More | Exact | Literal | Digits | Value | Invented |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pages, Base → Guard | -7 | −0.036 | −0.364 to +0.208 | 12 | 6 | 13 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| Pages, Base → Learned | -16 | −0.081 | −0.386 to +0.193 | 13 | 7 | 11 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| Pages, Learned → Guard | 9 | +0.046 | −0.019 to +0.091 | 1 | 25 | 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| All lines, Base → Guard | -12 | −0.060 | −0.407 to +0.195 | 116 | 474 | 112 | 28 / 23 | 14 / 5 | 2 / 1 | 2 / 2 | 1 / 0 |
| All lines, Base → Learned | -21 | −0.105 | −0.426 to +0.177 | 123 | 465 | 114 | 30 / 23 | 15 / 5 | 2 / 1 | 2 / 2 | 1 / 0 |
| All lines, Learned → Guard | 9 | +0.045 | −0.017 to +0.090 | 2 | 693 | 7 | 0 / 2 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| Less familiar, Base → Guard | 5 | +0.030 | −0.267 to +0.317 | 93 | 372 | 99 | 16 / 17 | 8 / 4 | 2 / 1 | 2 / 2 | 1 / 0 |
| Less familiar, Base → Learned | -4 | −0.024 | −0.300 to +0.308 | 100 | 363 | 101 | 18 / 17 | 9 / 4 | 2 / 1 | 2 / 2 | 1 / 0 |
| Less familiar, Learned → Guard | 9 | +0.055 | −0.023 to +0.100 | 2 | 555 | 7 | 0 / 2 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |

## CPU observation and independent checks

The three original study 61 Both readers each processed all 1,409
distinct padded inputs in FP32 on four CPU threads, one model at
a time. The only duplicate was an identical Base and Learned crop.
Every batch had 32 inputs except the final partial batch in each
width class. Times are seconds per process. Forward includes greedy
decisions. Copy covers storing logits. Elapsed also includes checks
and file writes. Peak RSS covers the full process.

| Seed | Load | Prepare | Warmup | Forward | Copy | Elapsed | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1217 | 0.317 | 0.099 | 1.070 | 41.715 | 0.049 | 43.948 | 1,124.2 |
| 1218 | 0.314 | 0.096 | 1.132 | 38.904 | 0.051 | 41.146 | 1,169.4 |
| 1219 | 1.377 | 0.096 | 1.267 | 42.015 | 0.223 | 45.721 | 1,101.9 |

Independent Python and compiled prefix searches agreed on all 16,908
winning raw paths. The compiled full search took 13.26 seconds and
the Python check took 33.67 seconds on separate concurrent four-core
allocations. Both searches share log probability and mixture code.
A separate probability-domain calculation checked 42,134,400 mixture
probabilities. The maximum absolute discrepancy was 4.45 × 10⁻¹⁶
or less. No frame winner differed. There were no malformed markers.

On all 705 original crops, all 8,460 CPU paths matched the archived
L40S paths both before and after logical mapping. We compared the
winning paths only across devices. Other batches and models need
their own precision checks.

A separate scorer reproduced every aggregate value, including
15,293 integer counts and 240 intervals. It reconstructed the same
report digest. See [the execution record](../finetune/hand_lines/GUARD98-RUN.md).

| Private evidence | SHA-256 |
| --- | --- |
| Crops | `1a2d3e58c473adb8460b6fa5a91b5e7aa902d91769e46132ea7cb12d635e8f51` |
| Process chronology | `286bd8010f78ff1f3e0e3c729a6072d20397d4cd190850ae2fa05a3660d825aa` |
| Observation lock | `0102d19e62cec574831a5862f006050fb52faf9fd8e2ff4675c182fc4300952a` |
| Matched decode | `7a1977088333bd86f34229db334259dbc5ad2e509497e2bb6fd769979a160d2e` |
| Outcome | `acf7a3c77ca186a09140cd89690dd231dfdccebdfcd730678ec4571c67ac101d` |
| Independent probability check | `41b187cc6f635960d29ac1fb6b1db9116c632c17cabe19bb41b3de78cd696871` |
| Independent scoring | `be343cc2fd389d4644e641ee2a21ade13dad54b3179a4d1fe04df7fe3dfa7916` |
