# Reusing frozen image features during handwriting training

## Prospective experiment · 17 December 2026

The fixed two-epoch [short-field recipe](OCR-FIELD-CONTRAST.md) visits
each of 15,492 training images and 996 development images twice. The
text adapters change. The vision encoder and projector stay frozen.
Can one L40S keep those projected BF16 features for the second pass,
and will that reduce total time after one-batch CPU prefetch?

Use only the full printed-base recipe at `5237448`. Do not reuse
projections when training even one vision block. Reuse is limited to
one parent instance in one process. Images can occur next to different
neighbors in the second shuffle. Equivalent pixels alone do not
establish identical BF16 results across packed batches.

## Checks before timing

1. On the same GPU, [replay the vision path](../finetune/ocr_adapter/projection_reuse.py)
   without an optimizer. Match the two actual shuffles, train and
   validation modes, 4,126 packed batches and the audited input order.
   Verify the pinned forward implementation, frozen visual weights,
   zero attention dropout in all 27 visual layers, unchanged CPU and
   GPU random states and finite features. Hash every contiguous slice
   of projected BF16 bytes, including all 1,024 features per visual token.
2. Require a matching observation, phase, patch grid and content hash.
   Any changed projection disqualifies its entire second-pass batch.
   Run that batch in full. Verify the ordered identities and grids in
   **both** passes. Reuse requires at least one training hit. Bound
   the payload to 12 GiB, inspect actual memory headroom first and
   account separately for model, temporary tensors and allocator space.
3. Retain the original prefetch worker and unchanged training loss.
   Store first-pass projections in one ephemeral device allocation.
   In the second pass return a packed projection at the same model
   boundary. The original image placeholder scatter, attention mask,
   multimodal positions and answer-token selection stay in effect.
4. [Compare](../finetune/ocr_adapter/compare_reuse.py) the complete job
   against the matching [prefetch control](OCR-INPUT-PREFETCH.md) on
   the same GPU. Require identical parent, training settings, manifests,
   target counts, losses and all 2,506,752 FP32 trainable parameter
   bytes. Report the audit cost separately and also include it for a
   one-time run. No deployment or checkpoint selection follows.

## Reproduction

Use a fresh copy of `5237448` in the isolated [training container](../finetune/ocr_adapter/README.md).
Add only `projection_reuse.py` and `compare_reuse.py` from this
experiment beside the old trainer. The program rejects other trainer
hashes. Use separate new output paths. The saved input audit and reviewed
feature audit are required for comparison.

```sh
set -- --model base --lab /lab --data /data --rehearsal --full --fields
python3 -B projection_reuse.py "$@" --audit --out /out/audit
# Inspect the aggregate counts and hash the audit.json file before replay.
python3 -B projection_reuse.py "$@" --reuse /audit/audit.json "$SHA" --out /out/cached
python3 -B compare_reuse.py /inputs /audit /prefetch /cached --reviewed "$SHA"
```
