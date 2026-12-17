# Do mixed-digit recognizers transfer to complete tables?

Study 62 exposed failures on repeated numeric words. This follow-up
uses the same [192 development pages](GRID62-PROTOCOL.md) and the
[frozen layouts](GRID62-OBSERVATION.md). The previous outcomes motivated
this comparison. It cannot count as a fresh test. No training, thresholds,
tuning, model choice, grammar, joining, script conversion or application
changes. No use of the protected numeric probe inputs.

## Decisions before inference

Use the [three homogeneous and three mixed training runs](PRINTED-NUMERALS.md)
plus three [Latin-weighted mixed runs](PRINTED-RETENTION.md) and one
original syllable-27 run. Each sibling pair has the same initialization
and frozen boundary head. Verify the ten distinct recognizers against
the two original model locks. Require the exact same output boxes at
every position. The parent is a reproducibility control. Require its
predictions byte for byte against the previous observer's standard
projection, including raw scores.

Take the same 1,357 anonymous, digest-sorted crops and all 3,297
occurrences. Use the unchanged [standard reader](../finetune/printed_words/read_scratch.py),
GPU batch 32 and a single L40S. First run the parent. Rotate the order
homogeneous, mixed and Latin by zero, one and two positions for seeds
1217, 1218 and 1219. Use one isolated process per checkpoint. Verify
each receipt and freeze all ten before scoring. Score raw projected
text and position only. No confidence transfer from the parent,
Reader checks, Gateway traffic or release decision.

## Endpoint

The primary comparison is mixed minus homogeneous **complete structured
tables** on the closed-cell route with at most 16 logical calls. Reuse
the original occurrence-based quality rules. Each of 32 sources
contributes four views and three matched seeds. Report all 384 repeated
readings, each seed and gains and losses, resampling 32 sorted sources
with replacement in Python Random(6901) for 5,000 draws. Give the
percentile 95% interval for the percentage-point change. Describe a
positive transfer only if the lower bound and all seed differences
are positive. The interval conditions on these seeds. Check every loss.

Secondary comparisons are Latin weighting versus mixed and both types
of mixed training versus the repeated parent control. Keep the three
routes, blank controls and non-table positives. Report exact word and
line positions, ordinary-word losses, both digit scripts, value errors,
leading zeros, and repeated positions whether they agree or differ.
Both mixed numeric words form the repeated line. Script mix, repetition
and leading zeros therefore cannot be isolated on this panel. Even a
correct reading in every view would test only these authors' examples.

| Lock | SHA-256 |
| --- | --- |
| Numeral models | `b730c7a0629f5ae465eb6f127e06169a93857160bab4411b267a9634a592f487` |
| Latin retention | `93b559f7ff25801687b21533761f3b875ed646ff9575c14d9141f74864a07731` |
| Grid 62 crop stage | `50bcd66aecbbf6f824cf3744d961babbb23f3dba5794eb6e2a05cdd999a66ce6` |
| Blind inputs | `cd26506cf5b6b0e5a2ae5f7e6790fc8dd3d440c19ea7a435d8d1f3c6b31a6597` |
| Parent projection | `5ba8f5d4c4541b464ed0bca90c3d2eb770a0a099d45458dbb365f708ae246956` |
