# Bengali AI project handoff

## Starting a short session

Follow [AGENTS.md](../AGENTS.md). Routine work defaults to Sol at low
effort in this trusted project. Keep one question per experiment and use
the [offline job runner](OFFLINE-JOBS.md) for training and benchmarking.
For a status request, check the saved receipt first. Reuse a completed
run and ask for one independent review at a major decision.
Check the [decision log](DECISIONS.md) before reopening a settled question.

## Purpose

Bengali AI develops and evaluates Bangla and English OCR models for
Document Reader. Document Reader owns page preparation, source positions
and user review. AI Gateway owns model access, caller identity and usage.
The current work is offline research. No model is approved for production.

Read the [roadmap](ROADMAP.md), [model operations](MODEL-OPERATIONS.md),
[acceptance proposal](ACCEPTANCE.md) and [handwriting data guide](HANDWRITING-DATA.md)
before starting a new experiment.

## Milestones

1. Establish data provenance and independent reproduction for each study.
2. Improve printed reading, word positions and numeric accuracy on fresh,
   held-out examples across image formats.
3. Resolve model licensing and response-format requirements.
4. Qualify a candidate with native word evidence, actual usage and
   independent checks.
5. Exercise the approved model through Gateway on one supervised GPU.
6. Seek product and platform approval before any live integration.

Handwriting and extraction continue as parallel research. Their current
results do not qualify a printed vision model.

## Recent findings

- Matched synthetic print tests showed an increase in Reader requests for
  manual review after JPEG compression. The [Reader comparison](https://github.com/zeshaq/comptech-document-reader/blob/main/bench/amounts/captures.md)
  reports 85 versus 426 warnings on 576 correct amounts.
- The handwriting detector reduced grapheme error rates on one 111-page
  diagnostic, but no page was exact and line boundaries remain unverified.
- Amount text can be read correctly and still be assigned to the wrong
  role. The independent [role test](../results/READER-ROLE99.md) supports
  checking the expected row and source evidence.
- Model agreement and high confidence still leave unflagged numeric errors.
  Preserve the original text and use independent validation.

## Continue the work

Use this worktree and a feature branch based on the intended revision.
Inspect `git status -sb` and `git log -5 --oneline` first. Preserve the
clean original checkout. To undo a local milestone, review
its diff and use `git revert <commit>` on the feature branch.
Keep model weights, raw predictions, credentials and customer data out of Git.
Check GPU reservations before any run. Use new output paths and keep
development, validation and held-out evidence separate.

The local GPU access procedure is intentionally kept outside this repository.
Do not put private network addresses, SSH details, service tokens or host
configuration in project documentation.
