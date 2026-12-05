# Gemma Bangla fine-tune

Helpers for a Bangladeshi Bangla fine-tune of Gemma 4. The published weights are [zeshaq/comptech-gemma-bangla](https://huggingface.co/zeshaq/comptech-gemma-bangla) (Apache 2.0).

- `scripts/box/` — filter open instruction data, build train/val jsonl, compare runs.
- `scripts/gen_synth.py` — generate additional Bangladeshi-style instructions.
- `scripts/train_lora.py` — LoRA fine-tune on chat jsonl.
- `scripts/eval_llm.py`, `judge_llm.py`, `probe_eval.py` — evaluation and probes (`probe_prompts.json`).
- `scripts/vllm-task-entrypoint.sh` — serve a snapshot and run eval, judge, generation or probes.

Point `DATA_ROOT` at your local jsonl. Do not commit training data or checkpoints.
