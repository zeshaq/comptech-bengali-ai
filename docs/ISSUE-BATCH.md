# Running an approved offline batch

Use the [dispatcher](../scripts/issue_batch.py) in a clean, pinned checkout.
It reads the named project through an authenticated GitHub CLI. Only the
seven numeric IDs listed below map to code. The issue title, body and
update timestamp contribute to an approval digest. None becomes a command.
The owner approves the bounded operations, independently of a GitHub label.
An issue-level study, publication, data release or training run still needs
its own approval. This queue cannot perform those operations.

| Issue | Offline preparation action |
|---|---|
| 36 | Verify fresh anonymous compute measurements |
| 28 | Reconcile a pinned private catalogue remotely using ordinal group IDs |
| 29 | Check the stored layer and mapping audits after intake |
| 40 | Check a private pair register after intake |
| 41 | Check scanner measurements after the pair inventory |
| 43 | Reproduce the [development error analysis](../results/ERROR-01.md) |
| 45 | Record a blocked training configuration after the audit |

## Admission and recovery

Create a new mode-0700 directory outside Git. Keep the private local.json
there with lab (archive root), hosts (two existing SSH aliases) and fixture
(path to a generated clean and scan pair). Only use a synthetic fixture.
Keep previously approved sources unchanged. Set the deadline in Unix
seconds. Use a clean dedicated worktree fixed at the reviewed commit.
Propose just the approved IDs with their dependencies.

```sh
umask 077
python3 -B -m scripts.issue_batch "$RUN" --propose 36 28 29 40 41 43 45 \
  --until "$DEADLINE" > "$RUN/proposal.json"
```

Review the proposal and paths against the approved scope. Install the
reviewed proposal as approved.json. Run the following as the ExecStart
command of an enabled user service with lingering, a private output
directory, read-only code and restart on failure. Set a service runtime
limit within the approved window. Do not edit a plan after admission.

```sh
python3 -B -m scripts.issue_batch "$RUN"
```

The runner refreshes the open-issue list before each action. A missing
or changed issue blocks that action. New IDs cannot opt themselves in.
A file lock serializes dispatch. Results are digest-checked on restart.
These handlers are repeatable offline operations. A crash before saving
completion may repeat the last action. Requests are sequential with a
30-second gap and at most one retry after 45 seconds for a transient
failure. Quota errors pause the plan. The cutoff and STOP marker prevent
new admissions. Check state.json, handoff.md and the individual private
receipts. A completed plan is inert. Use a new reviewed plan for further
work. The worker issues zero language model requests. No scheduling
depends on an open terminal.

## Inventory and calibration

[batch_tasks.py](../scripts/batch_tasks.py) supports separate offline checks.
For new intake, first use the [catalogue procedure](DOCUMENT-FACTORY.md)
with the reservation decision. The downstream command verifies its ledger
digest, classifies source families, counts duplicate groups and marks
every incoming PDF as quarantined. Nothing is deleted or moved.

```sh
python3 -B -m scripts.batch_tasks intake "$CATALOGUE" "$NEW_PRIVATE_DIR"
python3 -B -m scripts.batch_tasks compare "$ORIGINAL_PNG" "$NEW_PAIR_RECEIPT" --capture "$CAPTURE_PNG"
python3 -B -m scripts.batch_tasks preflight "$BPS_STAGE" "$NEW_PREFLIGHT"
```

Use registered grayscale images at the same dimensions. The comparison
measures mean absolute pixel error, ink coverage change and residual
error over five Gaussian blur settings. Alignment is an input assumption.
For the batch, pairs/pairs.json is an array of private records with
permission, aligned, prior_use_checked and text_verified set to true,
split set to calibration, and recorded terms, provenance and family.
Each original and capture field is a SHA-256 identifying a sibling PNG
named by that digest. No reuse across pairs. No registry means no cleared
pairs. A synthetic check alone never calibrates a physical scanner.

The training preflight verifies the exact legacy BPS training and dev
manifests and image hashes, excludes reserved writer groups, checks label
presence and rejects shared IDs, writer proxies or images. It records
the [existing LoRA recipe](../finetune/ocr_adapter/README.md), parent
revision, source hashes and paired inference options. It never opens a
test manifest or runs a model. Development validation is the trainer's
epoch loss. Evaluation requires a separate approved image-only input and
matched references. Do not point a historical test scorer at new labels.

## Monitoring and rollback

[The sampler](../scripts/fleet.py) reads CPU activity, available RAM,
home disk space and GPU telemetry on two approved hosts. A private
service may run the following until the same cutoff.

```sh
python3 -B -m scripts.fleet "$RUN/fleet.json" "$FIRST" "$SECOND" --repeat --until "$DEADLINE"
```

Pass `--batch "$RUN"` to the [local monitor](OFFLINE-JOBS.md#local-worker-dashboard).
It verifies aggregate receipt digests and drops samples over five minutes
old. The overnight queue remains a separate view. The sampler performs
read-only SSH requests roughly every two minutes, independently of the
one-minute HTML refresh. No network listener or paid provider is needed.

For rollback, stop and disable the batch and sampler user units. Remove
the batch override from the monitor service, reload the user manager and
restart the original local dashboard service. Retain the private receipts.
The CLI code can be reverted on its feature branch without changing data.
