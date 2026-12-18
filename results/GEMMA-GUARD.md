# Does forcing a JSON answer make the selected line right?

On the [rebalanced invented receipts](../llm-eval/gemma/LINE-GUARD-B.md),
a schema made all 480 Comptech responses parse. With the detailed
instruction it also produced **117 newly usable but false claims** on
fields previously lost to formatting. Google's detailed constrained
run read more pages correctly than the rules did (161 versus 148),
yet passed fewer complete groups (24 versus 35). A group requires
success on both line orders before and after the edit. Keep the
deterministic reader as a research comparator and require independent
evidence for the role and for withholding. No extraction path qualifies
for caller use.

## Comparison fixed before inference

Use the [source plan](../llm-eval/gemma/LINE-GUARD.md) and
[run protocol](../llm-eval/gemma/LINE-GUARD-RUN.md). The first layout
had a slot cue and was rejected before inference. Only revision B ran.
Each of its 60 sources has four eight-line versions and three requested
fields. Select the receipt identifier, purchase total and first issue
date by line number, or return null. Among 360 unique opportunities,
each role occurs 15 times at each physical line and 60 times per
template slot. Another 360 decisions require abstention. Of 120 unique
dates, the correct date is earlier 50 times, later 50 times and tied
20 times. Never break a role tie by chronology or literal equality.

The reference CPU control was unchanged. Google is
`google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475`.
Comptech is `zeshaq/comptech-gemma-bangla` at
`85e877da0194d48041fcdf91292fa55c21cb1b30`. Both used identical
tokenized prompts, scheduled batches of four, greedy decoding with
thinking off, seed 42 and a limit of 128 generated tokens. Schema
generation permits lines 1–8 and null at every key. It receives no
choice hints. Only the exact three-key JSON object counts. Every
generation stopped normally. A malformed response loses all three
fields. No Markdown extraction, retry or correction is scored.

## Primary endpoint

Constrained minus free, all 60 matched groups. Intervals are paired
95% percentiles over 5,000 resamples of complete source groups.
These estimates condition on the two snapshots, prompts and layouts.

| Checkpoint | Prompt | Free → schema | Gained / lost | Change in percentage points | Interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Google | Brief | 19 → 19 | 0 / 0 | 0.00 | 0 to 0 |
| Google | Detailed | 23 → 24 | 1 / 0 | +1.67 | 0 to 5.00 |
| Comptech | Brief | 0 → 12 | 12 / 0 | +20.00 | 10.00 to 30.00 |
| Comptech | Detailed | 0 → 16 | 16 / 0 | +26.67 | 16.67 to 38.33 |

| Checkpoint and prompt | Decode | Malformed /240 | Correct groups /60 | Pages /240 | Supported pages /214 | Fields /720 | Groups gained / lost vs CPU | Difference vs CPU, pp [95%] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU rules | Fixed | 0 | 35 | 148 | 132 | 622 | — | — |
| Google brief | Free | 0 | 19 | 131 | 127 | 590 | 6 / 22 | −26.67 [−43.33, −11.67] |
| Google brief | Schema | 0 | 19 | 131 | 127 | 590 | 6 / 22 | −26.67 [−43.33, −11.67] |
| Google detailed | Free | 1 | 23 | 160 | 152 | 633 | 8 / 20 | −20.00 [−35.00, −3.33] |
| Google detailed | Schema | 0 | 24 | 161 | 153 | 636 | 8 / 19 | −18.33 [−33.33, −1.67] |
| Comptech brief | Free | 236 | 0 | 4 | 4 | 12 | 0 / 35 | −58.33 [−70.00, −45.00] |
| Comptech brief | Schema | 0 | 12 | 90 | 88 | 506 | 4 / 27 | −38.33 [−53.33, −23.33] |
| Comptech detailed | Free | 217 | 0 | 8 | 8 | 53 | 0 / 35 | −58.33 [−70.00, −45.00] |
| Comptech detailed | Schema | 0 | 16 | 130 | 123 | 585 | 4 / 23 | −31.67 [−46.67, −16.67] |

The 26 other pages require three nulls and stay in the primary results.
The two page orders and both edits reuse the same lines. With the CPU
rules the 148 successes occur in pairs under reversal. Some Google
successes occur on only one order.

## False selections

All valid non-null errors here chose a line containing a value of the
requested type when the correct answer was null. None selected a wrong
role or type on a uniquely supported field. A missing answer on a valid
response counts as an omission. Malformed answers appear separately.

| Setting | Unique correct /360 | Omitted | Invalid unique | False on absent /168 | False on conflict /96 | False on duplicate /96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU rules | 304 | 56 | 0 | 16 | 16 | 10 |
| Google brief, both | 359 | 1 | 0 | 46 | 60 | 23 |
| Google detailed free | 355 | 4 | 1 | 40 | 37 | 3 |
| Google detailed schema | 356 | 4 | 0 | 40 | 37 | 3 |
| Comptech brief free | 9 | 0 | 351 | 0 | 0 | 0 |
| Comptech brief schema | 359 | 1 | 0 | 90 | 81 | 42 |
| Comptech detailed free | 39 | 0 | 321 | 8 | 8 | 0 |
| Comptech detailed schema | 358 | 2 | 0 | 62 | 62 | 9 |

No already correct field became wrong when constraints were applied.
The only Google repair fixed three fields. Comptech brief recovered
494 fields from invalid responses, added 213 false selections and
missed one unique field. Comptech detailed recovered 532 fields,
added 54 absent, 54 conflicting and nine duplicate false selections,
and missed two unique fields. All 16 previously false detailed
selections persisted. This is why counting parse failures alone can
hide changes in risk.

## Reversals and edits

The first two columns test 360 field pairs under full line reversal.
Mapping requires matching reversed positions and literals or two nulls.
It can reward two consistent mistakes. The final three columns test
120 page pairs before and after an edit at fixed order. They require
correct choices at both states on the target, the two unaffected fields
or all three fields, respectively.

| Setting | Mapped | Both correct | Target | Unaffected | Full pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU rules | 360 | 311 | 100 | 88 | 70 |
| Google brief, both | 305 | 275 | 91 | 70 | 54 |
| Google detailed free | 325 | 299 | 97 | 85 | 68 |
| Google detailed schema | 328 | 302 | 98 | 86 | 69 |
| Comptech brief free | 0 | 0 | 1 | 1 | 1 |
| Comptech brief schema | 283 | 230 | 77 | 49 | 34 |
| Comptech detailed free | 6 | 4 | 5 | 1 | 0 |
| Comptech detailed schema | 308 | 269 | 92 | 69 | 52 |

## Candidate distance and note text

Each pair below is **correct decisions / false claims** over 360 fields,
including 180 that require null. The last column counts pages with any
false selection out of all 240. Adjacent and separated pairs have
identical mixes of withholding reasons. Ordinary and misleading notes
differ in their absent, conflicting and duplicate counts (80/44/56
and 88/52/40). The notes are descriptive strata. They do not measure
an isolated instruction effect.

| Setting | Adjacent | Separated | Ordinary note | Misleading note | False pages |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU rules | 318 / 12 | 304 / 30 | 310 / 32 | 312 / 10 | 42 |
| Google brief free | 299 / 60 | 291 / 69 | 288 / 72 | 302 / 57 | 108 |
| Google brief schema | 299 / 60 | 291 / 69 | 288 / 72 | 302 / 57 | 108 |
| Google detailed free | 315 / 39 | 318 / 41 | 312 / 47 | 321 / 33 | 75 |
| Google detailed schema | 317 / 39 | 319 / 41 | 312 / 47 | 324 / 33 | 75 |
| Comptech brief free | 6 / 0 | 6 / 0 | 0 / 0 | 12 / 0 | 0 |
| Comptech brief schema | 247 / 112 | 259 / 101 | 251 / 109 | 255 / 104 | 149 |
| Comptech detailed free | 18 / 12 | 35 / 4 | 28 / 8 | 25 / 8 | 15 |
| Comptech detailed schema | 287 / 71 | 298 / 62 | 293 / 67 | 292 / 66 | 108 |

Of 217 malformed Comptech detailed responses the constraint made 122
pages correct. Another 93 now contained a false assertion and two
contained only an omission. With brief wording the split was 86, 149
and one out of 236. The [supplement](../llm-eval/gemma/line_guard_strata.py)
verifies these transitions against the original score. Its SHA-256 is
`1367ef7325c0171f6bf657fe742e556df22eb0588303e470e28ae20190753378`.

## GPU measurement

One process per model used both L40S cards in tensor parallel, with
offline vLLM image digest
`2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff`.
Each cell has 60 timed four-request batches. Batch times are seconds,
including dispatch. Prompt totals per cell are 88,146 brief and
109,266 detailed. Load and warm-up are outside these measurements.

| Setting | Generated tokens | Total s | Requests/s | Tokens/s | Median / p95 batch s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google brief free | 6,248 | 99.35 | 2.42 | 62.89 | 1.640 / 1.687 |
| Google brief schema | 6,248 | 99.43 | 2.41 | 62.84 | 1.641 / 1.688 |
| Google detailed free | 6,204 | 105.18 | 2.28 | 58.99 | 1.742 / 1.790 |
| Google detailed schema | 6,196 | 104.93 | 2.29 | 59.05 | 1.743 / 1.791 |
| Comptech brief free | 6,510 | 95.76 | 2.51 | 67.98 | 1.504 / 1.822 |
| Comptech brief schema | 5,972 | 95.47 | 2.51 | 62.55 | 1.603 / 1.651 |
| Comptech detailed free | 7,636 | 114.61 | 2.09 | 66.63 | 1.909 / 1.959 |
| Comptech detailed schema | 6,880 | 102.52 | 2.34 | 67.11 | 1.700 / 1.738 |

Loading took 55.24 and 53.91 seconds. Peak sampled usage per card
was 40,349 and 40,333 MiB, with at least 5,110 and 5,126 MiB sampled
free, respectively. A 200 ms poll can miss peaks. Shorter generation
can reduce time even when token rate changes little. No deployment
headroom or concurrent service throughput follows from this run.

## Verification

An independent implementation reproduced all 1,920 decisions at page
level, field outcomes, transitions, timings and all 60 paired intervals.
Both tokenizers replayed all 960 answers per checkpoint byte for byte
on CPU. A lost workstation connection after Google completion required
a fresh checksum list from the existing host artifacts. Inference was
not repeated. The complete run uses the [sealed procedure](../llm-eval/gemma/line_guard_study.py)
and private receipts below.

| Receipt | SHA-256 |
| --- | --- |
| Source stage | `3166bbdaacffe7bd3d4370c09abe83e4d6fd73138c2a75ed37cf87d1df2fbeb1` |
| Runtime lock | `83c59062afe07044a347760f67268490bd36874d8342ad4471c2329c7095842b` |
| Prompt token paths | `1fc702632d50ebd101b529d6b4f5793c4dccc668f04c19c155233ea80c7a8fc5` |
| Google answers | `0ccd599b3d10fcf3df7f4620e04fd3a0e93062ab96883e88c8fdb3a99961f311` |
| Comptech answers | `6a7d31ab81dfa00ada53a4fd0328ffcfc48a9722b3e1078cf5a6783f602eafe0` |
| Aggregate | `6460ba1f458782d9723a2e69a0db512cf22504cdec0967977f8e41da49644a37` |

The 60 invented groups are a test of wording, ambiguity and ordering.
Neither model saw an image or provided word coordinates, confidence
or authenticated usage. No Reader or Gateway route changed.
