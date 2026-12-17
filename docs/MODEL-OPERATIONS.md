# Model development and release queue

The Bengali AI repository owns training recipes, model evaluation and versioned model releases. Document Reader owns document preparation, geometry, response checks and caller integration. Comptech AI Gateway owns authenticated model access, limits and trace records.

## Parallel changes

Give each active development session a separate Git worktree and branch. Before editing, check the active branch, local changes and upstream changes. Use explicit commit hashes in comparisons. Keep training data, model weights, credentials and generated user content outside Git. Review one candidate change at a time before merging. A running training job must keep its own immutable settings and output directory.

## Next comparisons

1. Start from the published handwriting v1 checkpoint. Keep v2 variants experimental pending a new comparison on difficult handwriting and hallucinations. Include the printed base model for printed text.
2. Benchmark v3 and v5 separately on paragraphs, tables, scribbles and dark edges. Report missed and duplicated crops alongside character and grapheme errors. Include a grid with both merged cells and repeated values. A cell count must be checked against distinct source regions.
3. Test Gemma's Bangladeshi wording separately from factual extraction. Compare the base model and fine-tune on identical prompts. Require extracted values to point to a source span. Keep original readings alongside proposed corrections.
4. Record repository and model revisions, licence review, evaluation split, scorer version, generation settings, time, throughput, peak GPU memory, failure counts and the rollback target. Keep final evaluation examples out of training and prompt selection.

## Two-server commissioning

Follow [the local setup guide](LOCAL-SETUP.md) after confirming the actual hardware. Use a read-only inventory first. Check driver and GPU model, count, free memory, active jobs, topology, CPU, system RAM, disk space and internal connectivity. Assign GPUs by device identity after checking existing reservations. Keep separate directories per model revision and per experiment.

If both machines have two available L40S cards, start with printed and handwriting OCR on separate devices on the first machine. Test Gemma inference on one device on the second machine, leaving the other available for evaluation. Measure memory headroom before increasing context or concurrency. Schedule training separately from serving. Bind model endpoints privately and validate gateway-only access before product traffic.

Prove readiness with an invented page, gateway attribution, error handling and a rollback exercise. Test each service independently and under concurrent load. Keep existing model routes until the candidate passes the agreed release tests.
