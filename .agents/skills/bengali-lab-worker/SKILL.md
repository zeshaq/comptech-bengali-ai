---
name: bengali-lab-worker
description: Complete a single assigned offline Bengali AI Lab issue from a scoped worker packet, with focused verification and a short handoff. Use for scheduled implementation tasks.
---

Start with git status -sb and git log -1 --oneline. Read the current handoff through the next level-two heading using sed -n '1,/^## Research checkpoint/p' docs/SESSION-HANDOFF.md. Consult the historical sections only for a specific missing decision.

Use the packet's acceptance criteria and named paths. Inspect those files and their callers first. For an interrupted attempt, inspect its diff and test the partial result before editing. Reuse verified artifacts. Stop on conflicting edits or missing permissions.

Observe the intended test failure, implement the smallest change, then rerun focused tests and challenge one counterexample. Keep output to failing assertions and summary counts. Preserve the existing research controls.

Record the outcome, check and outstanding risk in the current handoff. Return a brief receipt. When a supervisor owns Git, leave staging and commits to it.
