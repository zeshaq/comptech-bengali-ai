# Bengali Lab hook diagnostics

The [hook definitions](../.codex/hooks.json) and [event handler](../.codex/events.py)
come from the bengali profile of `comptech-codex-hooks` at `b5a0886`. Events are advisory. Existing approvals,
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

## Two CLI profiles

Start either `codex` or `codex2` from this checkout. Review `/hooks`
in each CLI separately. The handler labels the default Codex home
(`~/.codex`) as `codex` and `~/.codex-2` as `codex2` using `CODEX_HOME`.
These labels follow the CLI configuration even if you switch logins.
Other homes and older records without labels appear as `unassigned`.
No login files are read. Each profile has its own session counters.

After each profile has delivered events, inspect its usage with

```sh
python3 -I -B .codex/events.py summary --account codex
python3 -I -B .codex/events.py summary --account codex2
```

Omit the filter for combined totals. Scheduled worker observations are
separate and may overlap with native events. Never add the two totals.

Run `python3 -B -m unittest discover -s .codex` for synthetic checks.
Verify the bundle from the shared repository with
`python3 -B install.py "$PROJECT" bengali --check` using the checkout
root as PROJECT. Disable definitions in `/hooks` before reverting the
installation commit.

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
