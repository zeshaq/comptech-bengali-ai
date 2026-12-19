# Bengali AI working agreement

Keep Codex usage low. Use one focused session for a concrete question or
change. Treat a request for status as read-only. For ordinary changes use
the project defaults. Reserve Astra for an explicitly requested design
decision or difficult diagnosis. Leave Persistent mode off by default.

* Start with `git status -sb`, the latest commit and
  [the short handoff](docs/SESSION-HANDOFF.md). Read only the relevant
  experiment and its required protocol. Preserve the original checkout.
* Before a change, trace the affected path. Reproduce the failure or
  measure the baseline first. Separate evidence from assumptions. For an
  investigation request, rank causes by measured impact, effort and risk
  and stop before editing.
* Define success using the [acceptance criteria](docs/ACCEPTANCE.md) and
  concrete inputs and expected outcomes. Test behavior changes first.
  Observe the intended failure, make the smallest fix and rerun the test.
  Challenge the result with a counterexample or a regression on the
  previous control. See the [digit examples](docs/DECISIONS.md).
* Work directly for routine tasks. At a major milestone use one independent
  reviewer for the changed evidence, scoring or release decision. Give the
  reviewer a focused question and artifact references. Avoid duplicate runs.
* For experiments, name one hypothesis, baseline, data split, metric and
  stop condition before starting. Run the requested comparison and its
  required controls. Record the decision and stop at that milestone.
  Leave follow-up ideas for a separate request.
* Use [standalone lab jobs](docs/OFFLINE-JOBS.md) and existing scorers.
  For repeated work, extend a reusable command with saved results.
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
* Use a dedicated feature branch. Commit verified milestones locally by
  named paths. Explain rollback. Obtain explicit approval before pushing,
  publishing or deploying.
* Close with changes, checks and their results, risks and the next decision.
  Update the handoff when state changes, the [roadmap](docs/ROADMAP.md)
  when milestones change and the decision log for consequential choices.
