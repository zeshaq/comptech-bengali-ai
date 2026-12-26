# One experiment across short sessions

Start with the question and stopping rule. For example, compare the
printed base at batch one and batch eight on the same development lines.
Check exact output agreement before interpreting speed. Reuse the first
run if its inputs, code, hardware and settings match. Keep any next
experiment separate.

## Codex defaults

[Project settings](../.codex/config.toml) select GPT-6.2 Sol with low
effort and allow one concurrent subagent. Use a single reviewer at a
major milestone. Choose Astra explicitly for a difficult research
question. Keep Persistent mode off for routine tasks. An explicit
session choice can override a project default. The settings apply to
trusted projects and do not impose a weekly spending limit.
See [Codex configuration](https://learn.chatgpt.com/docs/config-file/config-basic)
and [model selection](https://learn.chatgpt.com/docs/models).

## Run once on the lab host

Use [model operations](MODEL-OPERATIONS.md) and the
[existing L40S setup](OCR-BENCH.md). Use a private copy of the reviewed
revision with the repository layout intact and Python 3.9 or newer.
The [runner](../scripts/lab_job.py) stages only the required Python
files. It uses the locally installed image by digest with no pull,
network or model download. One command launches one job. It starts
no Codex session, scheduler, repeat run or service.

Set `LAB` to the existing private directory containing the shared
per-device locks, dependencies and snapshots. Set `INPUT` to the
prepared data for this recipe only. Set `PRIVATE` to a private output
parent outside Git. Confirm the reservation before setting `GPU_UUID`.
The runner checks the lock, UUID and idle state again before Docker.
The lock cannot grant a reservation.

Choose **one** Bash array for the intended job. The training examples
reproduce the [handwriting](../finetune/hand_lines/PILOT.md) or
[printed](../finetune/printed_words/README.md) control. Use their
respective frozen fitting arrays or complete synthetic stage. The OCR
benchmark takes a prepared image directory with `manifest.jsonl`.

```bash
job=(ocr --model base --batch-size 1)
# job=(ocr --model v1 --batch-size 1)
# job=(train-lines --arm logical --seed 1217)
# job=(train-print)
```

Run the following block in the lab shell. To check staging only, append
`--dry-run` to the job array before launching. This uses a fresh
directory and never contacts Docker or the GPU. The actual run needs
its own output. The launcher uses noninteractive Docker privileges.

```bash
set -eu
umask 077
work=$(mktemp -d "${PRIVATE:?}/experiment.XXXXXXXX")
out="$work/job"
printf '%s\n' "$out"
nohup python3 -B scripts/lab_job.py "${job[@]}" --lab "${LAB:?}" \
    --input "${INPUT:?}" --reserved-gpu "${GPU_UUID:?}" --out "$out" \
    </dev/null >"$work/launcher.log" 2>&1 &
```

Keep the printed path and the Git revision in the private experiment
notes. The job runs as a separate process. If the host ends all user
processes at logout, use the lab's existing persistent shell instead.

## Review later

Set `out` to the saved job directory. The first command reads only the
receipt. The second checks the recorded code and output hashes and
requires a completed job.

```bash
python3 -B scripts/lab_job.py show "$out"
python3 -B scripts/lab_job.py show "$out" --verify
```

Schema 1 includes the manifest hash, launch mode, launch state and
validation outcome alongside existing metrics and artifact hashes.
Use `show "$out" --verify --input "$INPUT"` to compare the recipe
manifest as well. Existing completed receipts remain verifiable.
This check covers the manifest. Keep the underlying data and model
snapshots frozen and verify them against their own study locks.

For a failed live job that staged sources and stopped before launch,
recheck the reservation and repeat the same recipe with a fresh
`--out` and `--retry-from "$out"` pointing to the original folder.
Use the original receipt in place. The runner checks the same manifest,
code, image, device and settings. An exclusive claim allows one retry
launch. A failed dry run, nonempty device lock marker, prior claim or
possible model execution requires investigation. Never clear a claim
to replay a model read.

The receipt records the last observed state. A killed process can leave
`running` behind. Check the actual process and reservation before any
retry. For a failure, inspect only the relevant part of `launcher.log`
or `job/private.log` privately. Never score partial files. Each
`artifacts/run` holds either the training report and checkpoint or
benchmark predictions, timings and summary. Keep those files private.

For **synthetic OCR lines only**, run the existing scorer on the
workstation with both verified jobs and the matching original input.
Save its aggregate output to a new private file. Other studies keep
their own scoring and data separation rules.

```bash
umask 077
set -C
python3 -B eval/score_ocr_lines.py "$INPUT" "$baseline/artifacts/run" \
    "$candidate/artifacts/run" > "$PRIVATE/comparison.jsonl"
```

Share a short decision, the revision, aggregate metric changes and
remaining errors. A completed job proves execution only. Require the
[acceptance checks](ACCEPTANCE.md) before any release recommendation.

## OPS-03 reservation drills

Run `python3 -B -m unittest scripts.test_lab_queue scripts.test_lab_job`
from the repository root. The [simulation](../scripts/lab_queue.py) uses
temporary lock files and injected idle checks. It models waiting capacity,
a fixed set of grants, queued cancellation and cancellation requested
while a worker is running. The context exits when the simulated worker
exits, so a cancellation request alone cannot free a slot.

Acquisition is nonblocking and ordered. A conflict or failed idle check
unwinds every lock from the attempt before the caller handles the error.
A rejected job is terminal in this simulation. The real launcher accepts
a single reserved UUID and retains the guarded retry policy. The drill
does not establish cross-host scheduling or actual container shutdown.

## Routine worker usage

Use the [worker skill](../.agents/skills/bengali-lab-worker/SKILL.md) for a
scoped offline coding job. Supply the issue, allowed paths, acceptance
checks and test command. Restrict initial handoff reading to the current
checkpoint. Retrieve only the sections or functions needed to resolve
a specific question. The supervisor owns retry limits and Git commits.

The [budget helper](../scripts/worker_budget.py) describes the current
nine-slot plan, including the initial reservation drill. The private
supervisor uses a reviewed copy. Specify Sol and low effort explicitly
in isolated clones, and check each CLI banner. Use a local receipt for
the last handoff. Before scheduling, verify prerequisite commits, reuse
completed outputs and distinguish review tasks from implementation.

Run `python3 -B scripts/worker_budget.py "$PRIVATE"` on the private
journal directory to regenerate `CURRENT-STATE.json` and `usage.md`.
The inputs are progress.jsonl and numbered CLI logs. The summary adds
reported CLI tokens across attempts. An interrupted or missing total is
unknown. Recorded tokens are a lower bound when any are missing. Targets
flag overruns for review. They never authorize more work or reduce the
required tests. Compare verified tasks of similar scope before claiming
any measured savings.

### Recovery and retry limits

The nine-slot controller holds one writer lock. Before another numbered
CLI request, the helper checks both logs for the slot. Two prior attempts,
an unverified model or usage total, or recorded spend at or above the
slot target blocks the request. Verified identical responses can still
be reused. This admission check cannot cap an in-flight response.

### Back-to-back review queue

After the coding slots, use [queue_runner.py](../scripts/queue_runner.py)
with the private session supervisor and budget helper in one private
directory. The command takes the approved cutoff as a Unix timestamp.
Only the three remaining review slots (#47, #30, #31) and the local
handoff are eligible. The session supervisor owns the prerequisite,
branch, test, writer lock, usage and report checks. No new implementation
work is selected.

Use an enabled user service with lingering and the existing read-only
worker restrictions. Disable the overlapping timers before starting.
Wait 30 seconds between slots. Retry a failed process once after 45
seconds only if prior usage permits it. An exhausted slot is marked
skipped. Independent reviews and the handoff can still run. A reported
account limit pauses the queue without switching profiles. Review the
account and usage journal before authorizing any further requests.

The private queue-state.json records attempts, next start time and
skipped slots. A restart resumes unfinished slots before the cutoff.
A published report prevents a duplicate call. The STOP marker blocks
new work. Completion, quota pauses and expiration persist across restarts.
Check the recorded status and the final handoff before declaring success.
For rollback, stop and disable the queue, retain the state and restore
only unexpired timers for unfinished slots. Never run both schedules.

### Two-host synthetic CPU check

From the project root run
`python3 -B -m scripts.pool_benchmark "$FIRST" "$SECOND" "$NEW_PRIVATE_DIR"`
as a standalone job. Use distinct time-synchronised Linux hosts with
Python 3.12, spare capacity for 40 and 24 workers and existing SSH access.
Only synthetic indices and benchmark code go to the workers.
The serial control runs on the first host. The distributed sweep splits
4,096 indices 5 to 3. The wall interval includes process startup and
teardown and excludes transport. The p95 values are per host.
See the [December measurements](../results/POOL-CPU.md).

### Selector 01 reproduction

[Selector 01](../results/SELECTOR-01.md) is an offline engineering
replay. It does not authorize live calls. To generate the reviewed
dashboard without the private archive, run the following from the
checkout. The existing synthetic inventory mode remains available.

```sh
python3 -B scripts/lab_dashboard.py --results "$HOME/Desktop/Bengali-AI-Lab.html"
```

For authorized reproduction use a fresh private output directory and
the verified development archive. The two host arguments identify
synchronised Linux machines with Python 3.12. Both input directories
are home-relative and contain the locked manifest. The first needs all
images and the second needs only indices 1536 through 2458. Stage only
authorized development crops with private permissions. Keep host names,
private paths, crop identifiers and CLI logs outside Git.

```sh
python3 -B -m eval.selector01 "$ARCHIVE" "$OUT/replay.json"
python3 -B -m scripts.pool_benchmark "$FIRST" "$SECOND" "$OUT/cpu" \
  --document-dirs "$FIRST_INPUT" "$SECOND_INPUT"
python3 -B -m scripts.selector_summary "$OUT/replay.json" "$OUT/cpu" > "$OUT/summary.json"
```

The projection targets the dated study only. Timing varies on rerun.
Review the numbers before updating the public aggregate, dashboard
narrative and digest together. Unreviewed snapshots fail closed.

### Virtual scanner

For a cleared PDF, choose a single page and a fresh private output
directory outside Git. The [scanner](../scripts/virtual_scan.py) uses
Poppler pdftoppm 24.02.0 and was tested with Pillow 10.2.0.

```sh
python3 -B -m scripts.virtual_scan "$PDF" "$NEW_DIR" --page 1 --dpi 300 --seed 26
```

Optional `--polygons` accepts a JSON list of ordered convex quadrilaterals
in clean rendered pixel-edge coordinates at the chosen DPI. Each point is
[x, y] from the top left. Each pair of PNGs counts as one original.
The receipt records the source digest, page, render settings and geometry.
The one uncalibrated recipe halves resolution, restores size, blurs, rotates
by a seeded sign and compresses as JPEG. The output keeps both polygon
sets and flags clipping. Review all pages, including missing or obscured
text, before downstream use. Reject any incomplete pair without a receipt.

Two seeded runs on one generated Noto Sans Bengali page at 144 DPI matched
exactly. Visual checks covered conjuncts, punctuation, leading zeroes and
both digit scripts. This validates the pipeline only. Physical calibration
and separate transfer evidence remain pending under the
[scanner protocol](DOCUMENT-FACTORY.md#virtual-scanner-experiment).

### Local worker dashboard

Run the [monitor](../scripts/worker_monitor.py) from a private copy of the
reviewed code, including the budget helper, dashboard and Selector 01
aggregate in their relative directories. Use the private queue root,
its user service name and a dedicated private HTML output.

```sh
python3 -B -m scripts.worker_monitor "$PRIVATE" "$QUEUE_UNIT" "$LOCAL_HTML"
```

The user timer refreshes the file once per minute. Open it in a browser.
The queue and service memory are local. Recorded CLI totals and retries
come from completed log imports. GPU reservations remain unknown.
Missing inputs produce an unavailable panel. Check the timestamp because
a stopped monitor leaves its last file in place. No web server or remote
polling is needed. To roll back, disable and stop the monitor timer and
restore the prior local HTML. This does not stop the supervised queue.
