# Bangla LLM evaluation

Scripts to run a bake-off on public Bengali benchmarks and a set of Dhaka-Bangla probes (`scripts/custom_prompts.json`).

For the pinned, network-disabled Gemma 4 comparison, see the
[receipt extraction, wording and GPU benchmark](gemma/README.md).

- `scripts/eval_llm.py` — automatic metrics on Belebele, Global-MMLU, MMMLU, IndicQA, Bangla MMLU (`hishab/bangla-mmlu`, licence not stated on the card), plus custom prompts.
- `scripts/judge_llm.py` — optional model-as-judge pass.
- `scripts/aggregate.py` — combine automatic and judge outputs (`DATA_ROOT`).
- `scripts/llm-entrypoint.sh` — download a snapshot from Hugging Face and run the eval.

See [zeteq.com/datasets](https://zeteq.com/datasets/) for source links and licences. An example Job is in `../deploy/llm-eval-job.yaml`.
