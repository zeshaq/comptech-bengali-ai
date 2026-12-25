# Bengali Lab hook diagnostics

The [hook definitions](../.codex/hooks.json) and [event handler](../.codex/events.py)
adapt the AutoML project hooks. Events are advisory. Existing approvals,
reservation checks and test gates remain authoritative.

## Native Codex events

Open a trusted Bengali project checkout in Codex. Use `/hooks` to review
the command, script and source before trusting each definition. A new
clone or changed definition may need review. Check for duplicate sources
when working in a linked checkout. See [Codex hook trust](https://developers.openai.com/codex/hooks/).

| Event | Recorded locally or returned to the session |
| --- | --- |
| SessionStart | Count and short project reminder |
| PreToolUse (Bash) | Count and reminder for selected Git, package and lab commands |
| PostToolUse (Bash) | Zero, nonzero or unknown exit |
| PostModelRequest | Attempts, outcomes, observed input and output, cached subset and missing counters by model and role |
| SubagentStop | Count |
| PreCompact | Snapshot of event counts |
| SessionEnd | Count |

Run `python3 -I -B .codex/events.py summary` to inspect the current
worktree's aggregates. Session IDs are hashed for private filenames
inside the Git metadata directory. Commands, prompts, tool output and
raw identifiers stay out of these counters. Missing usage remains
unknown. Count cached input as part of total input.

## Scheduled worker observations

The private controller imports a reviewed copy of the handler and passes
`observer(directory, job)` into the [budget helper](../scripts/worker_budget.py).
Use a private directory outside the checkout. The controller records
started, completed, failed and cached invocations alongside reported
CLI totals. A completed invocation means the CLI returned a response
under the configured model policy. Consult the job journal for test and
commit outcomes. A cache hit reuses an earlier answer.

Run `python3 -I -B .codex/events.py summary "$PRIVATE/hook-counts"`
where PRIVATE is the scheduler directory. Keep supervisor counts separate
from native model events and the usage report. Their coverage overlaps.
Only future invocations contribute. To roll back the scheduled integration,
restore the prior controllers and budget helper together between runs.
Disable individual native definitions through `/hooks`.

## Checks

Run `python3 -B -m unittest discover -s .codex` and
`python3 -B -m unittest scripts.test_worker_budget`. These use synthetic
events and temporary files. Check native counts after a trusted session
to verify delivery on that installation.
