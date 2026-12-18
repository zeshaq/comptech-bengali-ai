# Separating a receipt line's role from its status

**Do not advance this change.** Two forms of supervision produced
similar accuracy on 512 invented Bengali receipts. Separate recovered
248 field decisions and lost 254. It helped totals, hurt receipt IDs
and exchanged 104 correct dates for 104 others. Both learned methods
missed more supported values than they recovered. Existing lexical
rules did better overall and still made 190 false claims.

The [prespecified comparison](../llm-eval/gemma/ROLE93-METHOD.md)
used typed lines with exact character offsets. It tested selection
without OCR noise or geometry. It did not use Gemma, an API or any
document from a caller. One decision is exact when the method returns
the correct line and entire original span or correctly withholds an
unsupported claim. The supported and unsupported denominators are
both 768. An all-correct page requires all three decisions.

## Paired results

| Method | Exact / 1,536 | Supported hits | Wrong line | Omitted | False | Pages / 512 | Complete field blocks / 48 | Complete blocks / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always withhold | 768 | 0 | 0 | 768 | 0 | 68 | 0 | 0 |
| Rules | 1,070 | 492 | 10 | 266 | 190 | 200 | 12 | 1 |
| Direct | 908 | 344 | 16 | 408 | 204 | 108 | 9 | 0 |
| Separate | 902 | 324 | 10 | 434 | 190 | 98 | 7 | 0 |
| Direct 1217 | 912 | 328 | 10 | 430 | 184 | 114 | 8 | 0 |
| Separate 1217 | 836 | 204 | 6 | 558 | 136 | 80 | 5 | 0 |
| Direct 1218 | 932 | 372 | 20 | 376 | 208 | 126 | 10 | 0 |
| Separate 1218 | 944 | 368 | 10 | 390 | 192 | 128 | 9 | 0 |
| Direct 1219 | 910 | 320 | 12 | 436 | 178 | 112 | 9 | 0 |
| Separate 1219 | 918 | 344 | 22 | 402 | 194 | 108 | 9 | 0 |

Direct trained both outputs to say whether a line was eligible.
Separate trained one output for the right role and the other for
a claim still in force. The two ensembles averaged each output across
the three fits. Both averages had to exceed 0.5 on exactly one line.
Every method preserved all 768 choices under reversal, including
wrong choices. The reversed pages repeat the same evidence.

Separate minus Direct was **−0.39 percentage points**. Five wording
blocks improved, six declined and five tied. The descriptive 95%
interval was −7.29 to +6.25 points from 5,000 paired resamples of
16 whole blocks with PCG64 seed 9301. The three separate fit changes
were −76, +12 and +8 decisions. The lower limit, seed consistency,
supported hits, complete pages and absence checks failed. The two
checks on multiple current claims passed.

| Scope | Decisions | Rules exact | Direct exact | Separate exact | Gained | Lost | False removed | False introduced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Receipt ID | 512 | 390 | 320 | 282 | 68 | 106 | 32 | 34 |
| Total | 512 | 302 | 252 | 284 | 76 | 44 | 36 | 28 |
| First issue date | 512 | 378 | 336 | 336 | 104 | 104 | 52 | 44 |
| Unique and same role revoked | 192 | 108 | 84 | 78 | 32 | 38 | 0 | 0 |
| Unique and other role | 192 | 138 | 88 | 84 | 32 | 36 | 0 | 0 |
| Unique and other role revoked | 192 | 138 | 88 | 84 | 32 | 36 | 0 | 0 |
| Unique and same role revoked, equal literals | 192 | 108 | 84 | 78 | 32 | 38 | 0 | 0 |
| Absent, unequal literals | 192 | 156 | 180 | 180 | 8 | 8 | 8 | 8 |
| Absent, equal literals | 192 | 190 | 192 | 190 | 0 | 2 | 0 | 2 |
| Conflicting current claims | 192 | 116 | 96 | 104 | 56 | 48 | 56 | 48 |
| Duplicate current claims | 192 | 116 | 96 | 104 | 56 | 48 | 56 | 48 |

The first three rows break down decisions by role. The remaining
rows group the same decisions by evidence. The last two columns
count switches between no claim and a claim on an unsupported field.
Separate removed 120 such false assertions and made 106 new ones.
On both conflicts and duplicates those false claims fell from 96 to
88. They rose from 12 to 14 on absence. Different and equal values
in the two current claims share the same labels, so those apparently
identical improvements are repetitions of the same decisions.

A separate tally of changed lines found eight additional switches
between two wrong ID lines. On supported fields, Separate newly
selected a wrong line on four dates that Direct got right and two
totals it withheld. Counting these changes gives **120 newly selected
wrong lines** including reversals. A net reduction in errors can
coexist with many new ones.

## Why did recall stay low?

Counting each of the 96 eligible labels once, the Separate role
output passed 67 and the status output passed 62. Only 42 passed both.
Of the remaining labels, 25 passed role alone, 20 passed status alone
and nine failed both. Direct passed 44 eligible labels. Of 96 revoked
target labels, Direct accepted six and Separate five. Separate also
accepted one unrelated current label. Neither accepted any unrelated
revoked label. This diagnostic reuses the fixed thresholds.

Two independent authors supplied training and test phrases. A separate
language review before inference clarified 18 test labels in seven
families. The review was by agents and provides no human validation.
The 384 typed test labels had zero exact overlaps with the 4,608
training labels. Excluding overlapping blocks therefore changes
nothing. Five unseen characters affected 72 labels and 552 of 3,072
occurrences across 12 blocks. All 384 encoded sequences remained
distinct. The test also has lexical cues. For example, every target
date label contains প্রথম and none of the other date labels do.
Training includes some frames describing incorrect information alongside
explicit cancellations. Phrasing, repetition, class
balance and the small number of blocks limit interpretation.

## Reproduction and review

Use the [data builder](../llm-eval/gemma/role93_data.py) and
[models](../llm-eval/gemma/role93_model.py) at `6f9d0d3`, training
phrases at `5ae65ec`, reviewed test version `1996b1b` and
[scorer](../llm-eval/gemma/role93_score.py) at `02e7540`. Train on
the staged training terms only. Restore all six models and check
initial tensors and order within pairs before accessing the anonymous
pages. Store all outputs privately and verify the prediction replay
before loading references. No service or release changed.

Each 52,290-parameter CPU model used 8,640 deterministic FP32 AdamW
steps on one thread. Six concurrent fits took 229.70–270.27 seconds
each. The six-model prediction and baseline pass took 6.91 seconds
for 512 pages, excluding initialization and the scoring replay.
The workstation used Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 2.5.1
and Safetensors 0.8.0 with CUDA hidden. All 20 tests passed.

| Private receipt | SHA-256 |
| --- | --- |
| Training | `333bc3f47d295ea9e2831f6c6588428e5a9bfc2270ff312c0ac53cfadcc10bbb` |
| Panel | `574ae28548d84a2a94eb43ae1c1450dd5ddbef7a784c850078aa644856a2677e` |
| Model lock | `b1ccbb54259a42db7b79d03dacece7e26dd38071aca85d556a06a95ec117e068` |
| Blind run | `636e8ae470a94b86148ac7351663b3595269cee23b3e7b7f0f975545b2b1e090` |
| Score | `f5e1db5f6847ef23f1643cc4d4ab0ce06352b96425e409fe9c267d51247c6137` |
| Independent verification | `f3a0736e5d19cb2f8c19d202df54cf61f58a8460cfa20c3af50d18b09e5e6757` |

An independent implementation reconstructed the two language sources,
all supervision, the 512 pages and 3,072 spans. A complete in-memory
replay matched every initial and final tensor digest, every order
and all 360 epoch losses. Independent prediction and scoring reproduced
36,864 probabilities, 15,360 decisions, all counters, intervals and
the final score bytes. The audit retained no additional trained model.
