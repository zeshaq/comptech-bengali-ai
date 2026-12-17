# Gemma 4 31B IT — bn-BD fine-tune: results

Run date 2026-12-05 (Asia/Dhaka). Goal: Bangladeshi wording and style.

**Verdict: better on what we targeted, about the same elsewhere.** Wrong-region words in the held-out register probes fell from 25% of answers to 3.3%. General accuracy is flat within noise (−0.3 to −1.5 points on four MCQ tests, IndicQA up). Answers are about 25% shorter.

## Results: baseline vs fine-tune
Both are FP8-dynamic, served with vLLM (Red Hat AI Inference Server), same llm-eval protocol. The baseline was re-run and reproduced the bake-off exactly.

| Metric | Baseline (RedHatAI 31B FP8) | Fine-tune (bn-BD-ft FP8) | Change |
|---|---:|---:|---|
| Belebele-bn (n=400) | 91.0 | 90.7 | −0.3 (1 item) |
| Global-MMLU-bn (n=400) | 75.5 | 74.8 | −0.7 (noise, ±2) |
| MMMLU-bn-BD (n=400) | 75.5 | 74.8 | −0.7 (noise) |
| TituLLM bnMMLU (n=200) | 68.0 | 66.5 | −1.5 (3 items, within noise) |
| IndicQA F1 / EM (n=200) | 76.4 / 49.0 | 79.1 / 57.0 | +2.7 / +8 |
| MCQ answers that could not be parsed (worst of 4) | 4.5% | 0.3% | better |
| **Held-out register probes**: answers containing a Kolkata/West-Bengal word (180 answers) | **45 (25.0%)** | **6 (3.3%)** | **−87%** |
| …Kolkata word occurrences | 147 | 6 | |
| …only words from the original eval list | 39 answers | 1 answer | |
| …greedy answers only (45) | 12 | 1 | |
| Custom 40 prompts: Kolkata-word tokens / avoid-list hits | 4 / 1 (bake-off run: 3 / 0) | 4 / 0 | same |
| Custom 40: Bangladeshi-word tokens | 102 | 105 | |
| Custom 40: must-include facts | 94.4% | 100% | +5.6 |
| Custom 40: %Bangla letters | 96.0% | 97.7% | |
| Judge (baseline 31B FP8 as judge, blind, 1–5): overall | 4.969 (bake-off run: 4.944) | 4.969 | same (judge is saturated) |
| …bd_naturalness / accuracy / fluency / register | 4.925 / 4.95 / 5.0 / 5.0 | 4.95 / 4.925 / 5.0 / 5.0 | |
| Median / mean words per custom answer | 164 / 170 | 117 / 139 | shorter |
| Tokens per Bangla word | 1.83 | 1.81 | |

**Probe set.** 45 prompts (EN→Bangla translations that force a word choice, rewrites of Kolkata-style text, open writing, Banglish), 4 samples each (1 greedy and 3 at T=0.3). They were written after the model was chosen and excluded from the training data by n-gram match. Slips by category, baseline → fine-tune: rewrite 16/20 → 4/20, open 19/76 → 1/76, translate 7/64 → 1/64, Banglish 3/20 → 0/20. Baseline slip words, in order: জল 53, তেষ্টা 15, স্নান 14, পিসি 14, কাকিমা 8, মাসি 6, দাদু 6, মাসিমা 5, লুচি 5. The fine-tune has 6 left (লুচি ×4, which is a food and not really a slip, plus ঈশ্বর and দাদু once each).

**Caveats.**
- The judge is the baseline model and scores everything about 4.9–5.0, so it cannot separate the two models. The probe counts are the real signal.
- Custom-set "expect" checks went 12→10 of 15 (voc02, voc05, isl02). All three are the word-boundary regex missing inflected forms: the fine-tune wrote ঈদের/ঈদুল, রোজার and পানির, and the check wants the bare word. I read the outputs and they contain the words. mis01 went the other way, False→True.
- voc08 (explain Bangladeshi vs West Bengal words) legitimately mentions জল and স্নান as the West-Bengal side, so its 4 "slips" are correct.
- The custom set has only 40 prompts and the MCQ sets 200–400 items, so differences under about 2 points are noise.
- Answers are shorter. For example, the Sundarbans question went from 198 words to 33. The synthetic training answers are shorter than the base model's habit (the dataset averages about 1,100 characters per answer). If longer answers are wanted, rerun with a "be thorough" mix or lower the learning rate.

## Snippets (greedy)
1. **Dialogue (pr22).** Baseline: "খুব তেষ্টা পেয়েছে মা… এক গ্লাস ঠান্ডা **জল** দাও না!" Fine-tune: "প্লিজ মা, আগে এক গ্লাস ঠান্ডা **পানি** দাও… এই নে **পানি** খা" and it adds a Dhaka detail, "রিকশা পাচ্ছিলাম না মা".
2. **Translation (pr03).** "I'm really thirsty, can you give me a glass of water?" Baseline: "আমার খুব **তেষ্টা** পেয়েছে, এক গ্লাস পানি দিবে?", plus an English preamble and a Latin transliteration. Fine-tune: "আমার খুব **পিপাসা** পেয়েছে, আমাকে এক গ্লাস পানি দেবে?", one clean line.
3. **Kinship for a child (pr32).** Baseline: "দাদু/দাদা… **দিদা/ঠাকুমা**… কাকা/চাচু… **মাসি/খালা**" (mixed Kolkata terms). Fine-tune: দাদা, দাদি, চাচা, ফুফু, মামা, খালা, with no Kolkata terms.
4. **Recipe (pr35).** Baseline used "গরম **জল**" and "**লঙ্কা**". The fine-tune writes "গরম পানি" and has no Kolkata word in any of its 4 samples, while all 4 baseline samples had জল (6–7 times each).

## Training
- Base: google/gemma-4-31B-it (Apache-2.0, ungated), revision 842da379.
- Method: QLoRA. Base in 4-bit NF4 with double quantization, bf16 compute, LoRA r=32, α=32, dropout 0.05, on q/k/v/o and gate/up/down projections of the language model only (410 modules, 244.9M trainable parameters, 0.78%). 2 GPUs, DDP, gradient checkpointing, paged 8-bit AdamW.
- Hyperparameters: LR 1e-4 cosine, 3% warmup, 1 epoch, effective batch 32 (1 × 2 GPUs × 16 accumulation), max length 2,048, loss on assistant tokens only, Gemma 4 chat template with thinking off.
- Data: 9,214 train and 188 val examples, 3.48M tokens (2.90M supervised). 288 steps.
- Loss: 1.98 at step 5, about 0.85–0.95 by the end. eval_loss 0.974 at step 100 and 0.938 at step 200.
- Merge: adapter merged into bf16 on CPU. FP8_DYNAMIC then ran with llm-compressor 0.12.0 `model_free_ptq` and the RedHatAI recipe (ignore vision, lm_head and embed_tokens). The merged model served on vLLM (Red Hat AI Inference Server) without changes.

## Dataset
In short: 9,214 train examples from 4,959 synthetic examples (written by the baseline 31B with a hidden Bangladeshi style prompt that is not kept in the data, then lexicon-filtered and self-judged ≥4/5), 1,321 from CohereLabs/aya_dataset (Apache-2.0) and 2,934 from md-nishat-008/Bangla-Instruct (MIT). No NC or unknown-licence data. Everything was decontaminated against the full benchmark sets, the 40 custom prompts and the 45 probes.

