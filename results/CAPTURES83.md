# Printed amounts before and after JPEG compression

**Preserve the original pixels when available.** At JPEG quality 78,
the Original field reader lost 184 previously correct readings and
recovered 15. Exact readings fell from **97.61% to 95.17%**.
The change was −2.445 percentage points with a paired 95% interval
of −3.096 to −1.794. This meets the [predeclared test for a
compression loss](../finetune/printed_words/CAPTURES83.md).
At quality 48 the exact rate fell further to 85.75%.

**Keep independent numeric review.** On the quality 78 images,
three recognizers agreed on the same wrong reading at the same
coordinates, each scoring at least 0.99, on 60 of the 2,304 amounts.
Even before compression they agreed on 30 errors. None of the three
processing modes establishes that a caller supplied a complete single
amount.

## Matched images and readings

The [source panel](../finetune/printed_words/CAPTURES83-DATA.md)
contains 2,304 invented amounts, 192 two-amount controls and 64 paper
controls. We supplied each fixed rectangle once without compression
and twice with separate JPEG encodings of the original pixels.
Quality numbers refer to this encoder. No real pages or cameras
were involved. All 7,680 images passed through all three processing
modes and each of the three frozen mixed-digit recognizers.

Each rate on single amounts uses 6,912 readings per capture. Exact
means one region, a half-open box at intersection over union ≥0.50
with the original ink, and NFC-exact text including symbols,
punctuation, leading zeroes and script. For uncertainty we resampled
2,304 sources, keeping all seeds and captures together in each of
5,000 paired draws. No model training or threshold fitting used this
panel.

| Method | Original | Quality 78 | Quality 48 |
| --- | ---: | ---: | ---: |
| Original field | 6,747 | 6,578 | 5,927 |
| Robust field | 5,074 | 2,305 | 1,843 |
| Robust line | 4,171 | 1,899 | 1,453 |

Original field uses the original ink estimator and suppresses all
internal cuts. Robust field keeps that assumption and changes foreground
detection and contrast processing. Robust line uses the same foreground
and the frozen Varied classifier to select word boundaries.

| Comparison on single amounts | Gained | Lost | Change in pp | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original field, 78 minus original | 15 | 184 | −2.445 | −3.096 to −1.794 |
| Original field, 48 minus original | 2 | 822 | −11.863 | −13.122 to −10.619 |
| Robust field, 78 minus original | 0 | 2,769 | −40.061 | −42.057 to −38.020 |
| Robust field, 48 minus original | 0 | 3,231 | −46.745 | −48.799 to −44.690 |
| Robust line, 78 minus original | 75 | 2,347 | −32.870 | −34.968 to −30.917 |
| Robust line, 48 minus original | 79 | 2,797 | −39.323 | −41.406 to −37.254 |
| Robust field minus Original field, original | 53 | 1,726 | −24.204 | −25.998 to −22.410 |
| Robust field minus Original field, 78 | 2 | 4,275 | −61.820 | −63.817 to −59.823 |
| Robust field minus Original field, 48 | 13 | 4,097 | −59.086 | −61.054 to −57.133 |

All three seeds declined at quality 78. On 77 sources fewer seeds were
correct, on six more seeds were correct and on 2,221 the count tied.
Original field retained a valid box on every single amount at every
quality. Its integer coordinates stayed identical on 5,532 readings
at quality 78. Even there 50 texts and all 5,532 raw scores changed,
with 41 losses and one gain. At quality 48 there were 4,014 identical
boxes, 221 changed texts, 4,013 changed scores, 201 losses and two gains.

## Where errors concentrate

| Original field | Readings per column | Original exact | Quality 78 | Quality 48 |
| --- | ---: | ---: | ---: | ---: |
| Seed 1217 | 2,304 | 2,253 | 2,195 | 1,968 |
| Seed 1218 | 2,304 | 2,250 | 2,196 | 1,995 |
| Seed 1219 | 2,304 | 2,244 | 2,187 | 1,964 |
| Contrast 104 | 3,456 | 3,304 | 3,168 | 2,656 |
| Contrast 200 | 3,456 | 3,443 | 3,410 | 3,271 |
| Sans | 1,728 | 1,726 | 1,725 | 1,595 |
| Sans bold | 1,728 | 1,728 | 1,725 | 1,664 |
| Serif | 1,728 | 1,603 | 1,494 | 1,202 |
| Serif bold | 1,728 | 1,690 | 1,634 | 1,466 |
| 17 px | 1,728 | 1,563 | 1,465 | 1,029 |
| 21 px | 1,728 | 1,728 | 1,661 | 1,522 |
| 27 px | 1,728 | 1,728 | 1,724 | 1,656 |
| 33 px | 1,728 | 1,728 | 1,728 | 1,720 |
| ASCII digits | 2,304 | 2,250 | 2,222 | 2,003 |
| Bengali digits | 2,304 | 2,250 | 2,182 | 1,959 |
| Alternating scripts | 2,304 | 2,247 | 2,174 | 1,965 |
| Leading zero | 3,456 | 3,383 | 3,290 | 2,981 |
| Other initial digit | 3,456 | 3,364 | 3,288 | 2,946 |
| Bare decimal | 3,456 | 3,452 | 3,423 | 3,178 |
| Taka prefix and grouping | 3,456 | 3,295 | 3,155 | 2,749 |

These overlapping groups are descriptive. The smallest two sizes
accounted for 165 of the 169 net losses at quality 78. The grouped
format also adds a currency sign, so that comparison cannot isolate
the effect of commas.

| Original field on singles | Original | Quality 78 | Quality 48 |
| --- | ---: | ---: | ---: |
| Exact digits, preserving script | 6,904 | 6,875 | 6,546 |
| Exact digits after folding script | 6,904 | 6,875 | 6,546 |
| Punctuation was the only text difference | 157 | 293 | 595 |
| Currency changed | 0 | 4 | 44 |
| Dropped leading zero | 0 | 0 | 5 |
| Wrong / scored at least 0.99 | 102 / 6,765 | 211 / 6,600 | 295 / 5,819 |
| Wrong / three-way agreement at 0.99 | 30 / 2,231 | 60 / 2,157 | 84 / 1,867 |

The last row counts each source once. Three-way agreement requires a
nonempty singleton with identical normalized text and integer box from
all three readers. A digit match still allows a wrong decimal point.
At quality 78, punctuation alone explains 293 of 334 complete-field
errors. The risks remain even when every digit keeps its script.

## Other foreground and control results

All counts below include three seeds except the agreement columns,
which count each source once. A two-value success requires both words
in order and correctly located. A one-region response overlapping both
references counts as a merge. Blank outputs count as detections even
when the recognizer emits an empty string.

| Method and capture | Singles with complete positions / 6,912 | Singles with extra regions¹ | Wrong / agreed singles | Exact pairs / 576 | Merged pairs | Blanks with nonempty text / 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original field, original | 6,912 | 0 | 30 / 2,231 | 0 | 576 | 0 |
| Original field, 78 | 6,912 | 0 | 60 / 2,157 | 0 | 576 | 0 |
| Original field, 48 | 6,912 | 0 | 84 / 1,867 | 0 | 576 | 0 |
| Robust field, original | 5,187 | 0 | 2 / 1,599 | 0 | 576 | 192 |
| Robust field, 78 | 2,583 | 0 | 3 / 713 | 0 | 576 | 191 |
| Robust field, 48 | 2,538 | 0 | 1 / 546 | 0 | 573 | 191 |
| Robust line, original | 4,212 | 2,559 | 0 / 1,326 | 336 | 0 | 192 |
| Robust line, 78 | 2,031 | 4,542 | 1 / 598 | 229 | 6 | 192 |
| Robust line, 48 | 1,812 | 4,716 | 1 / 440 | 200 | 9 | 192 |

¹ This column counts single amounts that produced more than one
region. A sole misplaced region can also leave an unmatched prediction.
The following table counts every missed reference and extra region
on the 6,912 single-amount readings. Only a located singleton can
receive digit credit or count as a punctuation-only error.

| Method and capture | Misses / extras | Exact digits / folded digits | Punctuation only | Wrong / singletons at ≥0.99 |
| --- | ---: | ---: | ---: | ---: |
| Robust field, original | 1,725 / 1,725 | 5,102 / 5,102 | 14 | 10 / 4,870 |
| Robust field, 78 | 4,329 / 4,329 | 2,345 / 2,352 | 22 | 19 / 2,185 |
| Robust field, 48 | 4,374 / 4,374 | 1,887 / 1,890 | 19 | 8 / 1,688 |
| Robust line, original | 1,833 / 6,366 | 4,187 / 4,187 | 9 | 1 / 4,029 |
| Robust line, 78 | 4,260 / 12,744 | 1,921 / 1,926 | 10 | 7 / 1,826 |
| Robust line, 48 | 4,353 / 11,607 | 1,467 / 1,467 | 2 | 6 / 1,356 |

Both robust modes detected regions on every blank, Original field
on none. No two-amount or blank control gave a single answer scoring
at least 0.99. Rejecting such controls does not protect real single
amounts from high-scoring misreads.

## Reader handoff and checks

Document Reader's independent `bench/amounts/captures.md` at `704f612`
found 85 to 426 requests for inspection on 576 correct supplied readings
when the pixels changed to JPEG 78. That experiment measured the
checker. Here the OCR itself lost exact readings on different images.
Never combine the denominators or assume a downstream checker will
catch these errors. Preserve the original image for verification.
The [separate training experiment](../finetune/printed_words/AMOUNTS86.md)
has its own predeclared data and protocol.

One L40S ran three isolated processes. Each covered 240 batches of
32 with all three routes. Timed batch sums were 19.469, 19.721 and
19.696 seconds. Peak Torch allocation was 221.48 MiB and reservation
732 MiB. These timings exclude cold setup and transfer between hosts.
The [verifier](../eval/print_captures83_study.py) reproduced positions
and confirmed invariant geometry across seeds. A second implementation
checked 89,750 values with zero disagreements, including all intervals.

| Private record | SHA-256 |
| --- | --- |
| Host, seed 1217 | `16467bd5585e028c3ef8b3af0911676213da54c5227cb910be6b410fed4daf71` |
| Host, seed 1218 | `3bcc699510a76113360303b25c3edfa88687f2fd037916b718f92285b6fa5386` |
| Host, seed 1219 | `a7d336f076bcb523abe5a714af2e91fd104e671fc1e47d629ad1bb7c8d6f840a` |
| Aggregate | `ad89cce4b3dce7b48728e05540d5bce95c32d6dd71e4f54f206a319384ff8edb` |
| Independent check | `704f0e99e1e4a9430e78e1698e7806110b36c81660f4b94ef94fd55c77df4722` |
