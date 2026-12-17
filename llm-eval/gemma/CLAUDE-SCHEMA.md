# Does native JSON change the accuracy of Claude on invented receipts?

## Follow-up fixed after the ordinary comparison

The [original run](ANTHROPIC65.md) had extensive Markdown wrapping
and incomplete responses. Keep its official results including both
[uncertain deliveries](ANTHROPIC65-INCIDENT.md) unchanged. Use a
new treatment consisting of the same user message, sampling options,
128-token limit and checkpoint with Anthropic's
[native JSON output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
Use the precise [local schema](line_guard_run.py), preserving its
property order and allowing any integer from one through eight
or null per field. No filtering of line choices. The service can add
its own schema tokens. Check actual usage and rerun the strict parser
on every returned answer. No correction, model retry or unwrapping.

Take two of the four source groups in every target × edit cell of
revision B (30 groups, 120 pages). Rank groups by ascending SHA-256
of UTF-8 `schema66/` followed by the source group identifier. Take
the first two with no inspection of answer status, wording or score.
Keep both states and reversals. Retain the original page order and
alternate model order by the new page rank, Haiku first at rank zero.
This panel is a subset of an examined development experiment. It is
ineligible for training or a fresh acceptance claim.

Use only the previous two pinned synthetic message streams. Keep
all private documents and model predictions local. Separate credentials
from every request asset and all logs. One approved HTTPS endpoint
on the workstation, no tools or app traffic. Carry forward USD 1.519063
for prior nominal charges and reserves against a **combined USD 2.50
ceiling**. Reserve at least 5,120 input and 128 output tokens per new
call at the original rates, separately checking each full pair. Stop
on unexpected billing categories, changed model or unaccounted
delivery. Connection establishment may retry before any HTTP send.
No paid retries. Never resend an attempted slot. Freeze all response
receipts before scoring. Incomplete work can establish descriptive
counts only, with unattempted and missing slots both explicit.

## Endpoint

Require all twelve choices correct for each group. Report constrained
minus ordinary complete groups per model, plus the two fixed Gemma
schema controls and rules on the identical 30 groups. Show source
gains, losses and descriptive 95% percentile intervals over 5,000
paired resamples with Python Random(6601) and sorted source IDs.
Report exact pages, fields, unique choices, false claims by cause,
format errors, caps, measured tokens and reserve separately. Treat
a transport gap as a failed page, separate from provider output
errors. Count how many false claims on previously invalid pages become
possible. No service, production eligibility or deployment changes.
