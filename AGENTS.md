# Bengali AI working agreement

Keep Codex usage low. Use one focused session for a concrete question or
change. Treat a request for status as read-only. For ordinary changes use
the project defaults. Reserve Astra for an explicitly requested design
decision or difficult diagnosis. Leave Persistent mode off by default.

* Start with `git status -sb`, the latest commit and
  [the short handoff](docs/SESSION-HANDOFF.md). Read only the relevant
  experiment and its required protocol. Preserve the original checkout.
* Work directly for routine tasks. At a major milestone use one independent
  reviewer for the changed evidence, scoring or release decision. Give the
  reviewer a focused question and artifact references. Avoid duplicate runs.
* For experiments, name one hypothesis, baseline, data split, metric and
  stop condition before starting. Run the requested comparison and its
  required controls. Record the decision and stop at that milestone.
  Leave follow-up ideas for a separate request.
* Use [standalone lab jobs](docs/OFFLINE-JOBS.md) and existing scorers.
  Keep long training and benchmarks independent of a live chat. Reuse
  verified artifacts. Read a compact receipt first. Avoid continuous
  polling and large logs. Follow through on work requested for this session.
* Run focused tests for the changed behavior. Reserve a broad suite for
  cross-cutting changes, release checks or an explicit request. Preserve
  the study's integrity and acceptance checks.
* Keep data, weights, predictions, logs, credentials and host details out
  of Git. Check reservations before GPU use. Use offline jobs, new private
  output directories and separate training and held-out evidence. Keep
  live model access behind AI Gateway. No implied deployment or paid calls.
* Close with a short result, evidence location, limitations and the next
  decision. Refresh the handoff only when the project state changes.
