# A smaller handwriting error rate with one lost line

**Learned crop margins saved 225 grapheme edits on 111 real
handwritten pages.** The error rate fell from 21.172% to 20.840%.
The same reader improved on 63 pages, tied on 12 and worsened on 36.
A corrected crop exceeded the width limit and received an empty
reading. That lost line fails the [coverage requirement](../finetune/hand_lines/MARGINS88.md).
No page was fully correct. Keep the original boxes and original
readings available. No deployment, selection or tuning follows from
these pages.

We transferred the three [edge models](MARGINS79.md) without refitting.
The detector supplied the same 2,065 rectangles, page assignments and
order as the [earlier layout comparison](BONG76.md). **Base** kept
those rectangles unchanged. **Median** applied a fixed per-edge
correction from training. **Learned** predicted the corrections from
the original ink. All three used the same three [Both readers](HAND-VARIATION.md).
The primary comparison used the fixed character prior. The second
decoder used the same visual predictions without the prior.

## Where the gain came from

With the prior, improved pages saved 369 edits, including 161 on the
ten largest recoveries. Worse pages added 144 edits. The median page
saved one edit. Across the 49 writer labels, 31 improved and 13
worsened. The pooled rate change remained negative after dropping any
one label. Repeated labels may cover different people, and one writer
can have more than one label.

| Decoder | Change | Grapheme edits | Rate change in points | Paired 95% interval | Pages better / tied / worse | Labels better / tied / worse |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prior | Learned − Base | −225 | −0.332 | −0.536 to −0.150 | 63 / 12 / 36 | 31 / 5 / 13 |
| Prior | Median − Base | −85 | −0.125 | −0.258 to +0.001 | 53 / 20 / 38 | 29 / 4 / 16 |
| Prior | Learned − Median | −140 | −0.206 | −0.386 to −0.046 | 55 / 7 / 49 | 26 / 3 / 20 |
| Beam | Learned − Base | −224 | −0.330 | −0.543 to −0.132 | 60 / 9 / 42 | 32 / 2 / 15 |
| Beam | Median − Base | −84 | −0.124 | −0.257 to −0.004 | 54 / 20 / 37 | 27 / 4 / 18 |
| Beam | Learned − Median | −140 | −0.206 | −0.391 to −0.034 | 56 / 12 / 43 | 26 / 3 / 20 |

Intervals use 2,000 paired resamples of the same 49 labels. The first
row is the planned primary comparison. The others are descriptive.
Changes use the unrounded rates.

| Decoder | Change | Saved / added edits | Median edits per page | Median page change in points | Pooled range omitting one label in points |
| --- | --- | ---: | ---: | ---: | ---: |
| Prior | Learned − Base | 369 / 144 | −1 | −0.273 | −0.381 to −0.269 |
| Prior | Median − Base | 197 / 112 | 0 | 0.000 | −0.155 to −0.107 |
| Prior | Learned − Median | 302 / 162 | 0 | 0.000 | −0.237 to −0.161 |
| Beam | Learned − Base | 369 / 145 | −1 | −0.142 | −0.363 to −0.272 |
| Beam | Median − Base | 209 / 125 | 0 | 0.000 | −0.145 to −0.098 |
| Beam | Learned − Median | 306 / 166 | −1 | −0.119 | −0.235 to −0.159 |

## All readings

All comparisons include 67,844 reference graphemes, 105,615 Unicode
code points and 16,792 whitespace-delimited words. Empty readings
keep their place in the page join. No page was empty, lacked detections
or contained a truncated reading or unresolved marker. Each empty
crop occurred on a different page within its route.

| Decoder | Margins | Grapheme edits | GER | Code point edits | CER | Word edits | WER | Empty crops |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prior | Archived Base | 14,364 | 21.172% | 19,053 | 18.040% | 7,473 | 44.503% | 1 |
| Prior | Base | 14,364 | 21.172% | 19,053 | 18.040% | 7,473 | 44.503% | 1 |
| Prior | Median | 14,279 | 21.047% | 18,946 | 17.939% | 7,431 | 44.253% | 1 |
| Prior | Learned | 14,139 | 20.840% | 18,791 | 17.792% | 7,298 | 43.461% | 2 |
| Beam | Archived Base | 14,806 | 21.824% | 19,063 | 18.050% | 7,699 | 45.849% | 1 |
| Beam | Base | 14,806 | 21.824% | 19,063 | 18.050% | 7,699 | 45.849% | 1 |
| Beam | Median | 14,722 | 21.700% | 18,947 | 17.940% | 7,699 | 45.849% | 1 |
| Beam | Learned | 14,582 | 21.493% | 18,809 | 17.809% | 7,607 | 45.301% | 2 |

## Changed digits and lost coverage

**With the prior, the ordered decimal sequence changed on 31 pages.**
That comparison tells us which readings disagree. It cannot assign
the change to a specific field or establish which value is correct.
Each cell below gives changed text, changed literal digits, script-only
digit changes and changed digits after folding script. Folding uses
Unicode decimal values one by one, preserving leading zeroes and
ignoring other characters. All reading metrics retain the original
script. Crop comparisons use raw text and page comparisons use the
normalized full transcript.

| Decoder | Change | Crops out of 2,065, text / digits / script only / folded | Pages out of 111, text / digits / script only / folded |
| --- | --- | ---: | ---: |
| Prior | Learned − Base | 1,476 / 68 / 0 / 68 | 111 / 31 / 0 / 31 |
| Prior | Median − Base | 1,014 / 43 / 0 / 43 | 103 / 22 / 0 / 22 |
| Prior | Learned − Median | 1,477 / 57 / 0 / 57 | 111 / 27 / 0 / 27 |
| Beam | Learned − Base | 1,655 / 83 / 7 / 76 | 111 / 32 / 3 / 29 |
| Beam | Median − Base | 1,190 / 56 / 3 / 53 | 103 / 28 / 1 / 27 |
| Beam | Learned − Median | 1,682 / 69 / 5 / 64 | 111 / 33 / 2 / 31 |

Each count of changed raw crop paths equaled the corresponding
changed-text count. Every learned comparison lost the same one
supported reading in each decoder. The 1,525-pixel natural width
exceeded the 1,520-pixel usable width. No previously empty crop
recovered. No method clipped a corrected edge to a page boundary
or used the fallback. There are no reference line rectangles here.

| Change | Moved boxes | Changed natural widths | Changed width buckets | Wider / narrower / lost support |
| --- | ---: | ---: | ---: | ---: |
| Learned − Base | 2,062 | 1,962 | 82 | 50 / 31 / 1 |
| Median − Base | 1,956 | 1,212 | 6 | 6 / 0 / 0 |
| Learned − Median | 2,062 | 1,971 | 80 | 46 / 33 / 1 |

## Reproduction and ownership

* The [frozen procedure](../finetune/hand_lines/MARGINS88-RUN.md)
  specifies the crop, model and scoring digests. Independent reconstruction
  matched all 6,195 rectangles and every supported pixel array. Of
  6,194 supported uses, 6,081 were distinct. In Base all 2,065 crops
  matched the original pixels. Every crop changed its batch neighbors,
  2,017 changed position inside a batch and 49 changed batch size.
  Both decoders reproduced all archived Base paths, crop strings,
  page strings and totals, with zero digit differences.
* Each L40S observation ran 192 batches. Forward passes took 3.239,
  3.236 and 3.332 seconds. Copies took 0.386, 0.372 and 0.415 seconds.
  Peak allocator use was 642.85 MiB, with 2,258 MiB reserved. These
  times exclude model loading, raster preparation and CPU decoding.
  The eight-worker reference search took 79.98 seconds. The separate
  path checks covered all twelve paths for 5,814 crops, repeated the
  wide reference on 267 and verified both ensemble decodes on 6,081.
  A separate implementation reconstructed the aggregates and matched
  all 574 comparisons.
* Ayanabha Ghosh’s [Bongabdo (2023)](https://archive.ics.uci.edu/dataset/894/bongabdo)
  is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Changes include grayscale conversion, edge adjustments, resizing,
  padding, deduplication and machine transcription. Only anonymous
  raster arrays and their numeric inventory went to the isolated
  recognition process. Pages, identifiers, links, references and
  writer labels remained on the workstation. This is a repeated
  transfer diagnostic. Keep it outside training, selection and
  acceptance.

| Private receipt | SHA-256 |
| --- | --- |
| Three emissions | `c4387baf0a30db051878355c4e64cdcac41bfc1413abc9982f676a313599ec2b` |
| Decoded and verified | `8eef2b5c062bf91c2a2ea8bbf8cf915fbd067270aa9046dda698c33f65be9769` |
| Aggregate score | `3dd4f54a72080321c8f692629331ff11352d0b97750b96390439dda56db073c6` |
| Independent reconstruction | `44cb51d8e613c91066da4049c35aa040ae4b91a7d6232ba2c9398d6c6dac9e33` |
