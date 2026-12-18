# Offline snapshot evidence · 17 December 2026

**No snapshot is cleared for Reader.** The four private inventories
identify the exact staged benchmarks, including the cards, licences and
notices present on disk. [Model operations](../docs/MODEL-OPERATIONS.md)
tracks the release requirements. No model lock, serving image, grant or
endpoint was created.

| Benchmark | Revision prefix | Files | Staged bytes | Inventory SHA-256 prefix |
| --- | --- | ---: | ---: | --- |
| Printed OCR | `1429249a` | 14 | 1,930,317,232 | `10eee4e4e4f9` |
| Handwriting v1 | `89dff80b` | 15 | 1,930,383,439 | `bd308c850f69` |
| Google Gemma | `842da379` | 10 | 62,578,684,366 | `b53b26a690f7` |
| Comptech Gemma | `85e877da` | 23 | 33,300,497,958 | `a79a8b32a71b` |

The [inventory script](../scripts/snapshot_inventory.py) pins the full
revisions and digests. The digest covers a compact JSON array of
`[filename, byte count, lowercase SHA-256]` triples sorted by filename.
Keep detailed JSON private. The audit checked names, regular-file status
and sizes on both hosts. All 45 non-weight files matched earlier SHA-256
records on a fresh read. The initial inventory reused the 17 recorded weight checksums.
A subsequent full read with `--snapshot` at `f443d9b` hashed all 62 files,
including the 17 weights, directly on the two hosts. The four resulting
JSON files matched the archived inventories byte for byte. Recheck the
exact candidate at staging before any deployment.

The processor config, tokenizer JSON, tokenizer config and chat template
match byte for byte **within each model pair**. The two OCR preprocessor
configs also match. The [OCR benchmark](OCR-GPU-TRIALS.md) used RGB before
`OCR:` at `5ea3074` with the [PyTorch image](../docs/OCR-BENCH.md).
The [paired Gemma trial](GEMMA-GPU-20261217.md) used text at `2e9c30d`
with the [vLLM image](../llm-eval/gemma/lab.sh). The private handoff
records both benchmark image digests. Neither trial demonstrates native
Reader JSON with positioned words, scores, crop version and usage.

Gateway's `name_problem` at `bd35eb84c6` rejected 13 of the 62 filenames.
All four packages include a card and `processor_config.json` outside its
allowlist. The OCR packages add a tokenizer model and an upstream licence
file, and Comptech Gemma adds a notice. These are package differences.
Preserve the originals and review any proposed packaging with Gateway.
The [separate licence and contract checks](reader-gateway.md) still apply.

## Check the private evidence

Use Python 3.11+ on a trusted, read-only, flat snapshot directory ending
in `<repository basename>/<full revision>`. The first command rereads all
bytes and rejects changed content, missing files, extras and links. Choose
a new private output path. The second command checks a canonical saved
inventory against the pins without accessing any snapshot.

```sh
umask 077
set -C
python3 -IB scripts/snapshot_inventory.py --snapshot "$SNAPSHOT" > "$NEW_INVENTORY"
python3 -IB scripts/snapshot_inventory.py --review "$NEW_INVENTORY"
python3 -B -m unittest discover -s scripts -p test_snapshot_inventory.py
```
