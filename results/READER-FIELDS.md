# One printed value inside a known rectangle

**On 4,096 invented single-value fields, the mixed-script recognizers
reached 4,083–4,091 correct, positioned readings when internal word cuts
were disabled.** The normal line path reached 3,019–3,028. The same
change merged every one of 128 two-code controls. The caller would have
to know independently that a rectangle encloses exactly one value.
Keep general line reading unchanged.

## Paired trial with Document Reader

Reader locked `docs/plan-10.md`, the generator and the scorer at
`eed69f5f83b1965da73bf475a2c50fef1c7a620c`. It supplied 4,352 anonymous
480 × 96 grayscale PNGs. Each was the exact caller rectangle, with no
reference foreground, field class, text length or symbols provided.
The 256 positive groups each had four script combinations, two spacing
conditions and two captures. The eight kinds included dates, times,
grouped numbers and reference codes. The typography used familiar fonts.
Training and previous comparison values were excluded by digest.

Bengali AI used [ten frozen readers](PRINTED-NUMERALS.md). The
[paired observer](../finetune/printed_words/READ-FIELDS.md) retained the
measured foreground in both paths. The field path suppressed cuts
*before* recognition. It never concatenated guesses. The two modes ran
in separate offline processes at batch 32 for each checkpoint, alternating
which mode came first. Each mode had identical box lists across all
ten checkpoints. Every field box matched the extent of the standard
regions. Blank inputs yielded no boxes in either mode.

Reader scored all inputs in `bench/fields/README.md` at
`dce22d12c5bbadd7975b950de7a4cda7ccc6eddc`. Exactly one word had to
match the reference literally after NFC and have at least 0.5 intersection
over union with its box. Every omission, split and incorrect script
counted. Reader's second implementation matched all 9,730 counters.

| Training | Standard exact / 4,096 | Field exact / 4,096 | Recovered splits |
| --- | ---: | ---: | ---: |
| Parent | 1,967 | 2,699 | 732 |
| Replay | 2,043 / 1,956 / 1,985 | 2,789 / 2,702 / 2,736 | 746 / 746 / 751 |
| Single-script practice | 1,982 / 2,019 / 1,969 | 2,703 / 2,761 / 2,689 | 721 / 742 / 720 |
| Mixed-script practice | 3,028 / 3,024 / 3,019 | 4,091 / 4,088 / 4,083 | 1,063 / 1,064 / 1,064 |

Counts within each row follow seeds 1217, 1218 and 1219. Every standard
run split the same 1,064 positives, including 1,060 with extra spacing.
No singleton was missing or misplaced. Every gain was a recovered split.
The field mode lost no previously exact single-value input. On the 2,048
mixed-script appearances, the three mixed fits rose from 1,542 / 1,542 /
1,539 to 2,044 / 2,044 / 2,041 exact words. Across all 4,096 positives
they kept the correct decimal sequence 4,095 / 4,096 / 4,096 times.
That check alone ignores script, punctuation and letters.

All ten models passed all 128 blank cases under both methods. The
ordinary path read both codes correctly on all 128 two-code controls.
The field path lost every pair by returning one region. Across all 30,320
repeated same-box singleton observations, text remained identical, yet
28,001 raw CTC scores changed. The largest absolute change was 0.001647.
One wrong replay answer crossed 0.99 upwards. Changing segmentation
changes recognition batches and can change scores even on intact words.

## Secondary visual comparison

Reader’s separate `bench/fields/advice.md` check at `22d1667` compared each
reading with the shape of its printed digits. Across the ten runs,
2,974 of 10,640 repeated standard splits had agreement on **every**
fragment. Each mixed-trained run accounted for 380 of its 1,064 splits.
No such agreement established that the entire value had been returned
as one word. On the field path, among 26 remaining wrong words across
the three mixed runs, only one received an exact alternative. That
case involved a single script. Retain fragments and alternatives
separately from the original evidence.

## GPU cost and verification

One L40S ran ten jobs per mode. Time includes loading the PNGs, observing
ink, making any cuts, reading the resulting regions, decoding and device
synchronization. Exclude model loading, warmup and output writing.
Pool equally sized jobs by measured time. The median and p95 use all
1,360 batches per mode.

| Method | Regions per run | Seconds per run | Fields/s | Batch p50 / p95 ms | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 7,134 | 3.211–3.266 | 1,349 | 20.86 / 32.43 | 180.3 / 752 |
| Field | 4,224 | 1.804–1.867 | 2,371 | 12.94 / 15.60 | 102.6 / 176 |

The workload and the answers changed. The standard path used horizontal
compression on 54 inputs. The field path compressed 225 singles and
all 128 two-code cases. None of the single-value targets exceeded
the frame budget. This comparison does not include page detection,
network transport or production requests.

Ten CPU tests ran in the pinned container. Host and workstation checks
verified all twenty result pairs and 87,040 prediction identities and
box lists. Preserve the run index and raw files outside Git.

| Record | SHA-256 |
| --- | --- |
| Training exclusion list | `d7b766e8b9c24588d4dbb5f0dc072d4d0901db7026cf4e6bf861aa26edf84d37` |
| Model lock | `b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487` |
| Observer at `49a6d3c` | `e2eee4279e89cbc42db1ce6e595ba8cc4abc9a4cb6c4bbe1c7881f46b81ce686` |
| Input manifest | `1a2e0cffe3bc7f9bf6d1eab419eb4ec1969df9cadeea6302672ac353f497cd66` |
| Run index | `22f14ecc7161c1c716bce0052bae7336e86bc351cd114416de9d4943b4be53fd` |
| Reader aggregate | `3e9ce11d06c741817ebcc3ac2e4d99e39dc71da5cba83d8b59f636867a668a63` |

This is a closed comparison. Exclude it from training, prompt changes,
threshold fitting and selection. No application operation or model route
was added.
