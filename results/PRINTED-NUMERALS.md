# Mixed digit scripts in the printed word reader

## Fixed comparison · 17 December 2026

Can targeted practice with script switches improve reading a number
containing both Bengali and ASCII digits, without damaging ordinary
words or numbers written in a single script? This is an offline
experiment using only newly invented printed examples and the original
[synthetic training history](PRINTED-SCRATCH.md). Keep the independent
test outside training, calibration and model selection.

### Training

The reference is the syllable-trained model
`ec1743266c538b05aeac95ae9a987f253d3c0415a6c6c490efc39d79027448f2`.
Start each continuation at that same checkpoint. Freeze the entire
boundary classifier, including its running buffers. Use the original
recognizer, greedy CTC decoding and ink observations throughout.
The [training panels](../finetune/printed_words/NUMERAL-TRAIN.md)
change the scripts while holding the underlying numbers, punctuation,
fonts and counts fixed. The replay control instead revisits older
digit-bearing crops.

Every continuation sees 24,576 lexical examples from the original
training set, 24,576 from the syllable supplement and 24,576 from its
assigned numeric panel. Each subsample is fixed without replacement.
The [CPU builder](../finetune/printed_words/numeral_batches.py) checks
the complementary script pairs and entire prior numeric exclusion list.
The [trainer](../finetune/printed_words/train_numerals.py) reads the
sealed inputs, verifies the parent and uses the existing recognizer
optimizer, augmentation and loss. Run six epochs of 384 updates with
batch 192, AdamW, peak learning rate 0.00015 and the existing warmup
and cosine schedule. Use BF16 convolutional training, FP32 recurrent
layers and CTC loss. Report only the final epoch. Development monitoring
uses known word boundaries and never determines when to stop.

| Seed | First | Second | Third |
| --- | --- | --- | --- |
| 1217 | Replay | Homogeneous | Mixed |
| 1218 | Homogeneous | Mixed | Replay |
| 1219 | Mixed | Replay | Homogeneous |

### Blind reading

Use a fresh process for each model and split on one reserved L40S.
Freeze the ten checkpoint digests before staging any independent
evaluation images. Use the [blind predictor](../finetune/printed_words/read_scratch.py)
at batch 32 and the original image order. Keep labels and individual
outputs private. Check unchanged word boxes across the ten runs on each
input. Strict Torch determinism is not claimed for CTC training.

* Primary outcome is the count of **exact, located mixed numbers**
  in [2,048 single-flip images](../finetune/printed_words/NUMERAL-EVAL.md),
  mixed minus homogeneous training, averaged across matched seeds.
  Require exactly one predicted box, IoU ≥ 0.5 and exact NFC text
  including punctuation and digit script. Count splits, omissions and
  misplaced boxes as failures.
* Show the same outcome for the other 2,048 single-script images.
  Keep exact digit strings and ordered decimal values separate, retaining
  leading zeros. For controlled edits report both endpoints correct
  on the entire word, and whether both edited digit slots match in
  readings of the correct digit length. Report false readings among
  single positioned answers with raw sequence probability ≥0.99.
  That probability excludes segmentation uncertainty.
* Show paired gains and losses by seed. Use 2,000 paired resamples of
  whole groups with seed 1217. Keep the eight observations together
  and average seeds within group. The interval describes the rendered
  groups conditional on these runs. It does not measure variation over
  future training seeds. Include ordinary [development](../eval/printed_development.py)
  results on all 4,736 words, 2,048 nonblank lines and 128 blanks.

### Replay

Use the isolated software and [device checks](../docs/OCR-BENCH.md).
Archive the printed-word Python files from `f0e62e3` under `/code`.
Keep data and the checkpoint read-only and use a new owner-only output
folder each time. Prepare once without GPU access. For training mount
only the sealed panel and parent in addition to software. Use the
verified SHA-256 of the CPU receipt as `PANEL`.

```sh
python -B /code/train_numerals.py prepare --full /full --syllables /syllables \
  --numerals /numerals --out /out/run \
  --pin f9c0b4196be0586c834fb901df287904c783d2523c64ab33b17c751092574cc0
python -B /code/train_numerals.py fit --parent /parent --panel /panel \
  --out /out/run --arm "$ARM" --seed "$SEED" --pin "$PANEL"
python -B /code/read_scratch.py --model /model --model-sha256 "$CHECKPOINT" \
  --input /input --input-sha256 "$INPUT" --out /out/run --batch 32 --tag "$TAG"
```

## Results and independent review · 17 December 2026

Mixed training raised exact, located readings of mixed numbers from
**1,011 to 1,335 of 2,048** on average across seeds. That is 49.37% to
65.19%, a gain of **15.82 percentage points** (paired 95% interval
13.31 to 18.65). All models still split the same 693 mixed words per
run. On the older development set, mixed training introduced Bengali
digits into previously correct Latin words.

### Whole words and digits

The first three counts cover 2,048 mixed-script images. The next two
cover 2,048 single-script images. Whole-word exactness requires a single
located box and the complete transcription. The digit string must preserve
digit order, script and leading zeros. Digit values ignore script. Both
digit measures ignore non-digits, so they can miss changes to currency,
dates, decimal separators and letters. Single-script digit string and
value counts coincided in every run.

Across the 1,148 images whose first digit was zero, only 709 had one
located box. The last two columns count exact **whole words** and cases
where the observed digit values equal the target after removing exactly
one initial zero. This narrow error count misses other corruptions.

| Training | Mixed exact | Mixed digits | Mixed values | Single exact | Single digits | Leading exact | Zero dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 952 | 978 | 1177 | 1270 | 1298 | 573 | 4 |
| Replay 1217 | 1007 | 1024 | 1202 | 1273 | 1302 | 592 | 3 |
| Replay 1218 | 967 | 988 | 1174 | 1274 | 1300 | 582 | 3 |
| Replay 1219 | 973 | 994 | 1179 | 1268 | 1294 | 579 | 3 |
| Homogeneous 1217 | 1013 | 1022 | 1214 | 1288 | 1301 | 591 | 3 |
| Homogeneous 1218 | 1020 | 1027 | 1211 | 1291 | 1300 | 597 | 5 |
| Homogeneous 1219 | 1000 | 1009 | 1205 | 1292 | 1299 | 582 | 0 |
| Mixed 1217 | 1340 | 1346 | 1346 | 1291 | 1296 | 705 | 0 |
| Mixed 1218 | 1335 | 1345 | 1345 | 1289 | 1297 | 705 | 0 |
| Mixed 1219 | 1330 | 1342 | 1342 | 1285 | 1296 | 705 | 0 |

Each seed column below gives gains / losses from homogeneous to mixed
training on identical images. Changes and intervals are percentage
points over all 2,048 images in the indicated half. The 512 groups are
the sampling units. The parent is a single fixed model in every paired
comparison that uses it.

| Input | Outcome | 1217 | 1218 | 1219 | Change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | whole word | 330 / 3 | 320 / 5 | 335 / 5 | +15.820 | +13.313 to +18.652 |
| Mixed | digit string | 326 / 2 | 322 / 4 | 337 / 4 | +15.869 | +13.362 to +18.686 |
| Mixed | digit values | 134 / 2 | 138 / 4 | 141 / 4 | +6.559 | +5.143 to +8.154 |
| Single | whole word | 9 / 6 | 6 / 8 | 4 / 11 | -0.098 | -0.602 to +0.309 |
| Single | digit string | 1 / 6 | 3 / 6 | 3 / 6 | -0.179 | -0.618 to +0.146 |
| Single | digit values | 1 / 6 | 3 / 6 | 3 / 6 | -0.179 | -0.618 to +0.146 |

The single-script interval includes both small gains and small losses.
It cannot establish equivalence. On mixed images, homogeneous training
preserved values but changed at least one digit's script on 192, 184 and
196 images. Mixed training had zero such cases in each run. This count
allows concurrent non-digit errors. On readings with the correct digit count across both
halves, digit substitutions fell from 326, 316 and 333 to 6, 5 and 5.
The corresponding aligned digit counts were 20,194, 20,143 and 20,149
versus 20,189, 20,191 and 20,155. Unequal-length failures stay in the
whole-word and digit-sequence denominators.

Other exact-word comparisons give mean changes with paired 95% intervals
in percentage points. These share observations and serve as secondary
checks.

| Training comparison | Mixed inputs | Single-script inputs |
| --- | ---: | ---: |
| Mixed − replay | +17.22 [+14.70, +19.99] | +0.81 [+0.16, +1.50] |
| Mixed − parent | +18.70 [+16.00, +21.58] | +0.90 [+0.23, +1.61] |
| Homogeneous − replay | +1.40 [+0.73, +2.13] | +0.91 [+0.44, +1.46] |
| Replay − parent | +1.48 [+0.75, +2.15] | +0.08 [-0.11, +0.33] |

### The two controlled edits

Each edit type has 2,048 pairs. The left four counts cover a script
switch at one digit with the value held fixed. The right four cover a
one-digit value change with the scripts held fixed. Each count requires
both endpoints to succeed. The slot check requires the exact character
at the edited position and the correct digit count. Other positions may
be wrong. The string and values columns check all digits.

| Training | Script edit, words | Slot | String | Values | Value edit, words | Slot | String | Values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 868 | 905 | 890 | 1080 | 1049 | 1249 | 1073 | 1176 |
| Replay 1217 | 912 | 940 | 930 | 1104 | 1080 | 1255 | 1102 | 1193 |
| Replay 1218 | 879 | 910 | 899 | 1080 | 1059 | 1253 | 1083 | 1179 |
| Replay 1219 | 881 | 911 | 902 | 1082 | 1061 | 1250 | 1084 | 1178 |
| Homogeneous 1217 | 922 | 946 | 931 | 1117 | 1088 | 1256 | 1099 | 1199 |
| Homogeneous 1218 | 927 | 947 | 934 | 1113 | 1094 | 1255 | 1101 | 1195 |
| Homogeneous 1219 | 911 | 936 | 918 | 1109 | 1087 | 1254 | 1094 | 1194 |
| Mixed 1217 | 1220 | 1229 | 1225 | 1225 | 1253 | 1260 | 1259 | 1259 |
| Mixed 1218 | 1215 | 1228 | 1224 | 1224 | 1249 | 1259 | 1258 | 1258 |
| Mixed 1219 | 1210 | 1225 | 1221 | 1221 | 1245 | 1258 | 1257 | 1257 |

Only 1,238 script pairs and 1,269 value pairs had both endpoints located.
One endpoint lacked a single located box in 188 and 126 pairs respectively,
and both lacked one in 622 and 653. The same eight images generate both
sets of pairs. In a descriptive check of mixed readings within each group,
mixed training improved the number correct in 134, 133 and 136 groups
and reduced it in 2, 3 and 3. These group counts compare the same three
seed pairs as above.

### Frozen boundaries and high scores

**All ten models produced the same boxes** in each split. On the probe,
2,664 images had one box at IoU ≥ 0.5, 1,432 split into multiple regions,
and none had zero boxes or a misplaced singleton. None of the
6,965 regions per run yielded an empty transcript. Only 239 of the 512 groups had
a single located box on every view. In 86 groups every view split.

| Typeface | Split words / 1,024 | Mixed words located / 512 | Single-script words located / 512 |
| --- | ---: | ---: | ---: |
| Sans Regular | 128 | 444 | 452 |
| Sans Bold | 8 | 506 | 510 |
| Serif Regular | 866 | 83 | 75 |
| Serif Bold | 430 | 322 | 272 |

The fixed boxes limit the mixed half to 1,355 correct readings (66.16%)
and the single-script half to 1,309 (63.92%). Among the 1,355 located
mixed words, exactness rose from 74.61% to 98.52%. This conditional
comparison covers the subset that segmentation retained. The particularly high
Serif split rate makes it a poor estimate of overall accuracy. Typeface
counts describe this fixed-slot rendering and cannot isolate a font
effect on natural text.

The table conditions on a single located word with raw CTC probability
at least 0.99. Errors include any whole-word disagreement. Value errors
are the subset with an incorrect ordered sequence of decimal values.

| Training | Mixed eligible | Errors | Value errors | Single eligible | Errors | Value errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 1005 | 215 | 107 | 1213 | 1 | 0 |
| Replay 1217 | 1044 | 186 | 109 | 1229 | 1 | 0 |
| Replay 1218 | 1028 | 195 | 110 | 1225 | 1 | 0 |
| Replay 1219 | 1024 | 183 | 107 | 1222 | 4 | 0 |
| Homogeneous 1217 | 1059 | 206 | 109 | 1250 | 0 | 0 |
| Homogeneous 1218 | 1044 | 183 | 110 | 1249 | 0 | 0 |
| Homogeneous 1219 | 1069 | 229 | 109 | 1251 | 1 | 1 |
| Mixed 1217 | 1300 | 0 | 0 | 1253 | 2 | 2 |
| Mixed 1218 | 1293 | 0 | 0 | 1243 | 0 | 0 |
| Mixed 1219 | 1295 | 0 | 0 | 1242 | 0 | 0 |

Across the three mixed fits the mixed half had zero errors in 3,888
eligible readings, many on the same images. On single-script inputs,
two high-scoring answers in seed 1217 had incorrect digit values.
Another failure mode is invisible to the table. On **1,395, 1,382 and
1,393** of the 1,432 split images, every emitted fragment scored at
least 0.99 under mixed training. Each image still failed the single-word
task. These scores cannot certify the box count or the complete field.

### Regressions on the original development lines

All ten runs left every one of 128 blank lines empty. The word and line
columns require text and location, with correct order and no extras for
line success. The digits column counts words with all decimal values
correct. The next column covers words with Latin letters. Intrusions
count matched nonnumeric words that gained digits.
The last two columns condition on matching a reference box at score
≥0.99. Extra boxes have no matched reference.

| Training | Words / 4,736 | Lines / 2,048 | Digits / 1,888 | Latin / 1,055 | Intrusions | Errors ≥0.99 | Matched ≥0.99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 4700 | 2016 | 1883 | 1053 | 0 | 9 | 4688 |
| Replay 1217 | 4702 | 2018 | 1885 | 1053 | 0 | 8 | 4692 |
| Replay 1218 | 4702 | 2018 | 1885 | 1053 | 0 | 10 | 4705 |
| Replay 1219 | 4703 | 2019 | 1885 | 1053 | 0 | 10 | 4694 |
| Homogeneous 1217 | 4702 | 2018 | 1885 | 1053 | 0 | 7 | 4695 |
| Homogeneous 1218 | 4702 | 2018 | 1885 | 1053 | 0 | 7 | 4690 |
| Homogeneous 1219 | 4701 | 2017 | 1884 | 1053 | 0 | 8 | 4692 |
| Mixed 1217 | 4691 | 2007 | 1885 | 1042 | 11 | 7 | 4678 |
| Mixed 1218 | 4689 | 2005 | 1885 | 1040 | 13 | 7 | 4678 |
| Mixed 1219 | 4685 | 2001 | 1885 | 1036 | 17 | 8 | 4670 |

Mixed training lost 11, 13 and 17 previously correct Latin words against
the corresponding homogeneous fits. **Each loss replaced one Latin letter
with a Bengali digit.** Nine losses recurred in all three seed pairs.
None of these new errors scored at least 0.99. Mixed training recovered
one previously incorrect numeric word in seed 1219 and none in the
other two seeds. Correctness on the 2,879 Bengali-script words and
806 conjunct-bearing words stayed at 2,850 and 779 for both treatments.
Word categories overlap. These checks use the predicted regions on the
original lines. Epoch monitoring used known word crops.

### Timing and reproducibility

The nine continuation fits took 54.37–54.84 seconds each on the same
L40S, 492.60 seconds summed. Training processes reported 501.97 seconds
in total including staging and saving. Maximum allocated / reserved
PyTorch memory was 2,243.01 / 2,520 MiB. The timed prediction loop
includes image loading, segmentation, recognition and synchronization.
It excludes model loading (0.158–0.171 seconds), warmup and writing the
predictions. Throughput pools images and measured time across ten runs.
Latency columns give medians of per-run batch statistics at batch 32.

| Split | Images / run | Seconds / run | Images / s | Batch p50 / p95 ms | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numerals | 4,096 | 2.826–2.866 | 1,440.0 | 19.14 / 30.92 | 202.11 / 774 |
| Original development | 2,176 | 2.009–2.070 | 1,063.1 | 29.18 / 39.14 | 242.73 / 1,202 |

An independent CPU review checked the ten checkpoint files, unique reader
fingerprints, frozen cut tensors and buffers, pinned source files,
transferred output hashes and all 6,272 input PNGs. The 1,024 distinct
numeric value keys were in the reserved hash partition. All 512 groups
had the intended two changes in disjoint image columns. Stored inference
timestamps followed the checkpoint lock and the planned order.

A second implementation recomputed the 40,960 probe observations and
21,760 development lines from saved predictions. It reproduced all probe
slices and edited-pair counts, all 30 paired comparisons including
intervals, development word and line counts, edit errors, calibration
summaries and timing arithmetic. It used integer overlap tests, explicit
digit sequences and group multiplicities for bootstrap draws. The
following SHA-256 values identify the private evidence.

| Record | SHA-256 |
| --- | --- |
| Panel receipt | `6de39accd247cf8a333708e9326ad5e4f81421ca4a31258e94a574725c49bafa` |
| Ten-model lock | `b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487` |
| Numeral boxes, each run | `b57560d62b0f63428fd53c45079702f2e6b4717614a0ca6c9db64e8f3dee74a2` |
| Development boxes, each run | `f353a34496af8d52a2949e90e3d6f41694afc88f3e7b6c80eda30683d23274ee` |
| [Aggregate score](../eval/numeral_study.py) | `850bed543857801bf0e7953cda02d12e7ccde681cd1ffd27dbb2ad807712e5ee` |

This test remains closed to training, threshold fitting and model
selection. The group intervals condition on the three completed fits per
training recipe and the chosen synthetic designs. Repeating images across seeds
adds no new independent groups. The probe uses clean, isolated words
with one digit switched per mixed spelling. Results do not establish
performance on natural layouts, multiple switches, degraded scans,
real document frequencies or a Reader or Gateway service.

### Document Reader replay

Reader froze its glyph comparison before replay. At Reader `df1a91b`,
`bench/digits/numerals.md` and `docs/plan-9.md` report a second check of
all ten runs. The same 2,664 intact words met the location criterion in
each run. In 760 of the 1,432 split cases, one fragment overlapped the
reference by at least 0.5 IoU. Treating that fragment as a whole word
would conceal the extra output.

On the 1,355 located mixed inputs, Reader's pixel comparison proposed
a correct replacement for 138 of the 403 parent errors. Across the three
mixed-trained fits it recovered zero of 15, zero of 20 and zero of 25.
It found four useful single-script suggestions on each mixed-trained
fit. No located suggestion replaced a correct value with an error.
No suggestion on a split earned credit, and no model output was changed.
The Reader comparison at `3f09fa1` produced decision SHA-256
`683d917fac9833e33138fc141ed77087fc10965093dfb0c7f0b775cf67769b3b`
under both Pillow versions. Use [fresh supplied fields](../finetune/printed_words/READ-FIELDS.md)
to test the one-word assumption separately.
