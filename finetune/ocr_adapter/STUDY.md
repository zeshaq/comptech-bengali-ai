# Verify the five OCR development runs

Run [study.py](study.py) from the repository root. Use Python 3.12,
Pillow 10.2.0, RAQM and the [pinned Noto font](../../results/OCR-FIELD-CONTRAST.md).
The scorer runs on CPU. Use private, read-only copies of the evidence.

Supply the SHA-256 from a separate checksum of the final adapter file.
The verifier compares it with the training report and all five inference
summaries. Each manifest argument accepts a directory or its
`manifest.jsonl`. The last argument of each development option is a
completed directory containing `summary.json`, `predictions.jsonl` and
`batches.jsonl`. The scorer regenerates the matched fields locally.

```sh
python3 -B finetune/ocr_adapter/study.py \
  --study paired10 --model base --size small \
  --training "$TRAINING_JSON" --adapter-sha256 "$ADAPTER_SHA256" \
  --bn-small "$SMALL/train" --bn-full "$FULL/train" \
  --bn "$FULL/val" "$RUN_PREFIX-bn" \
  --bps "$BPS_DEV" "$RUN_PREFIX-bps" \
  --print "$PRINT_DEV" "$RUN_PREFIX-print" \
  --paper "$PAPER_DEV" "$RUN_PREFIX-paper" \
  --contrast "$RUN_PREFIX-contrast"
python3 -B -m unittest discover -s finetune/ocr_adapter -p test_study.py
```

| Study | Parent | Size | Recipe |
| --- | --- | --- | --- |
| `stock` | `base` or `v1` | `stock` | Omit both training and adapter options |
| `paired10` | `base` or `v1` | `small` or `full` | Blank controls at `71cd1bb` |
| `fields11` | `base` or `v1` | `small` or `full` | Half the controls replaced by printed fields at `5237448` |
| `vision12` | `base` | `small` or `full` | Blank controls plus four visual attention blocks at `ce09eec` |

The command emits a single aggregate JSON object after all checks pass.
Training and inference must use the same L40S within an arm. The archived
`stock` printed base used another L40S for the separate contrast probe.
Compare the per-split device hashes before interpreting timings. For the
full `fields11` base, `training.serial` records whether the wrapper supplied
both its profile and timing evidence. The expected batch order was
reconstructed from the six manifest partitions and both seeded shuffles.

All arms use the same 499 BN validation lines. `bn.wording` groups them by
exact normalized wording in the full BN training pool. The secondary
`bn.wording_by_pool` uses 23 lines shared with the small sample, 31 more
shared only with the full pool and 445 matching neither. A different line
break can conceal a shared passage. These groups cannot establish whether
a parent model has seen the words before.

The checks verify recorded hashes, settings and consistency. They cannot
authenticate an untrusted host. Keep raw predictions outside Git.
