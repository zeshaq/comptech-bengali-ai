# Bengali AI Lab implementation plan

The first dashboard should answer three questions. How many independent
pages can we use? Which sources still need review? Which experiment
supports each accuracy claim? Build the first view from the private
[DATA-01 receipt](WORK-PLAN.md#phase-5-preparation). Use synthetic
fixtures until a reviewed receipt exists.

## Delivery order

GitHub milestones group deliverables by area. They can progress in
parallel where the dependencies below allow it. The research phases in
the [work plan](WORK-PLAN.md) describe scientific decisions. Completing
a software milestone gives no permission to run a study or release a model.

| Milestone | First result | Dependency or decision |
| --- | --- | --- |
| Dataset inventory and governance | Reconciled catalogue and PDF text audit | Begin here. Protect existing evaluation splits. |
| Research infrastructure and distributed workers | Reproducible CPU concurrency benchmark | Start with generated fixtures and the offline runner. |
| Bengali AI Lab dashboard | Read-only inventory and experiment views | Use reviewed receipts for real counts. |
| Document Factory and virtual scanner | Verified pairs and a calibrated recipe | Clear source rights and validate references first. |
| Hybrid OCR engine | Error overlap and selective routing comparison | Owner selects study after the audit. |
| Model training and optimization | Matched real-scan transfer comparison | Require a licensed parent and disjoint sources. |
| Annotation and human feedback | Corrected references with independent review | Can begin on cleared development material after inventory. |
| Paperclip and AI research agents | Read-only trial with a measured cost | Optional, independent of OCR delivery. |
| Benchmarking and independent evaluation | Reproducible score and evidence report | Lock rules before a comparison. |
| Gateway integration and pilot qualification | Supervised trial and sealed pilot decision | Require explicit owner approval and a qualified package. |

## Dashboard and data contracts

1. **Inventory.** Show receipt date, source family, total and distinct
   files, pages, rights status, split, duplicates, exclusions and pending
   review. Drill down to aggregate reasons. Keep unknown values distinct
   from zero. Show stale or failed imports and the last validated snapshot.
2. **Research.** Compare readers on the same split, scoring version and
   denominator. Show omissions, extra words, numeric errors, referrals,
   latency and cost. Link to reviewed reports and GitHub tasks. Identify
   simulated and real measurements. The model registry tracks licence,
   version, native evidence and qualification state.
3. **Review.** In an authorized private view, show source ink next to
   each original reading. Highlight disagreements. Draw only native
   geometry. Record proposed corrections separately and route them to
   the annotation workflow. Never promote feedback directly into training.
4. **Operations.** Show queue depth, reserved capacity, resource usage,
   retries and failed stages. Add a visual workflow editor only after the
   same versioned workflow can be validated and replayed offline. Reject
   cycles, invalid inputs, missing budgets and unauthorized model calls.
   Training controls submit approved jobs and display checkpoint receipts.

A proposed first stack is React and TypeScript over a read-only FastAPI
service. Start with private aggregate receipts and DuckDB. Add PostgreSQL
for concurrent edits and use the existing identity provider for access
control before exposing private views. Enforce access on the server.
Keep raw data, machine identifiers and individual readings out of GitHub
and dashboard telemetry. Decide application repository placement before
implementation.

Each receipt needs a schema version, opaque run ID, source snapshot,
split, protocol and scorer revisions, model revision where applicable,
state, timestamp, counts with denominators and validation outcome.
Reject inconsistent totals or incompatible schemas. Reimporting a receipt
must leave a single result. A failed import preserves the last good view.

## Worker sizing and recovery

Use compute hosts for CPU work and storage, with the development machine
submitting jobs and fetching compact receipts. Start with the
[offline runner](OFFLINE-JOBS.md). Measure a serial control, then try 16,
32 and 64 CPU workers across the pool on the same representative manifest.
Treat 32 as a proposed initial operating point. The 64-worker experiment
can use a 40/24 split if current headroom permits. A configurable ceiling
of 128 is a design option. Validate each increase before enabling it.

| Example share at 64 | Workers |
| --- | ---: |
| PDF extraction | 12 |
| Image preparation | 14 |
| Scanner simulation | 14 |
| CPU OCR | 8 |
| Validation | 6 |
| Deduplication | 6 |
| Scoring | 4 |

Use a shared queue with per-host CPU, memory and scratch limits. Bound
nested threads and in-flight pages. Apply backpressure when memory or
disk limits approach. Measure pages per second, p95 latency, peak memory,
I/O wait, retries, failures and impact on other jobs. Require identical
output and complete accounting. Stop increasing concurrency on contention,
quality loss or a throughput plateau. Select the smallest pool meeting the
agreed budget. CPU inventory requires zero GPU slots.

For GPU work, schedule up to four logical slots only when reservations
and free memory permit. Acquire all slots for a multi-device job together.
Recheck before launch and release on completion or failure. Keep private
host mappings and storage permissions in the operations record. Test
interruption and retry with a fixture before distributing work. Key each
stage by inputs, code and configuration. Validate outputs before committing
a receipt. Resume only verified stages and reconcile interrupted model
reads against the study protocol before any retry.

Evaluate Dagster for recurring workflows and Ray for measured distribution
needs. Keep one scheduler responsible for each resource. Add monitoring
when periodic receipts cannot explain bottlenecks. The [Document Factory
plan](DOCUMENT-FACTORY.md#execution-and-tooling) lists candidate tools.

## Optional Paperclip pilot

Test whether agent coordination saves reviewer time on three completed,
sanitized research tasks. Compare with the same tasks managed through
GitHub alone. Start with one active agent, a fixed time and cost cap,
and approved read-only artifacts. A dataset analyst reconciles counts,
a research analyst summarizes evidence and an independent reviewer
checks claims against original receipts. Keep the reviewer independent
of the drafting context. Require human adjudication.

Record correct findings, missed discrepancies, unsupported claims,
reviewer minutes and total cost. Include a planted denominator mismatch.
Stop on unauthorized access, budget overrun or missed critical evidence.
Expand only if review time falls with equal or better correctness.
Keep GitHub as the task record. The pilot grants no job submission,
publication, deployment or held-out access. Any model integration needs
a verified Gateway path and approval for its cost.
