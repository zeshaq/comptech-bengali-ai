# Bengali LLM bake-off — results

**Status:** complete for this bake-off (2026-12-05, 02:23 Asia/Dhaka). Automatic scores are in for five models; the Gemma 4 31B judge has scored the 40-prompt Bangladeshi set (168 items, 0 unparsed). 32 Sarvam custom traces were skipped as unclosed `<think>` (8 short Sarvam answers were still judged, n=8 only). TituLLM was re-run once earlier; no third run.

**Method:** served with vLLM (Red Hat AI Inference Server), `max-model-len 8192`. Automatic benchmarks: Belebele-ben, Global-MMLU-bn and MMMLU-bn-BD (n=400 each), TituLLM-bnMMLU (n=200), IndicQA-bn (n=200). 95% CIs are normal-approximation. A 40-prompt custom set (Dhaka vocabulary, BD facts, letters, Islamic register, Banglish, misc.) was also scored by a **Gemma 4 31B** judge (blind, shuffled, 1–5 rubric: bd_naturalness, accuracy, fluency, register). Because the judge is the 31B model itself, treat its small lead over the 26B as tentative.

## Scores

Accuracy in percent. Unparsed share is shown in parentheses when it is not zero (counted as wrong). IndicQA reports F1 / exact match.

| Model | Belebele-bn | Global-MMLU-bn | MMMLU-bn-BD | TituLLM-bnMMLU | IndicQA F1 / EM |
|---|---:|---:|---:|---:|---:|
| **Gemma 4 31B IT FP8** | **91.0 ±2.8** | **75.5 ±4.2** (2.5% unp.) | **75.5 ±4.2** (2.5% unp.) | **68.0 ±6.5** (4.5% unp.) | **76.4 / 49.0** |
| Gemma 4 26B-A4B IT FP8 | 87.0 ±3.3 | 69.0 ±4.5 | 70.0 ±4.5 | 65.5 ±6.6 (0.5% unp.) | 72.0 / 41.0 |
| Qwen3.6 35B-A3B FP8 | 84.8 ±3.5 | 67.5 ±4.6 | 67.5 ±4.6 | 64.0 ±6.7 | 73.5 / 45.5 |
| TituLLM Llama-3.2-3B Instruct v2 | 18.5 ±3.8 (33.8% unp.) | 16.8 ±3.7 (24.3% unp.) | 17.5 ±3.7 (24.5% unp.) | 14.0 ±4.8 (33.0% unp.) | 16.9 / 0.0 |
| Sarvam-30B bf16 (FP8 at serve) | 21.8 ±4.0 (24% unp.)* | 5.8 ±2.3 (78% unp.)* | 3.8 ±1.9 (79% unp.)* | 6.5 ±3.4 (66% unp.)* | 0.0 / 0.0* |

Among parsed TituLLM multiple-choice answers the rate is still about chance (~28% on Belebele), so the low score is not just a parser problem.

* **Sarvam-30B accuracy is invalid under this protocol.** `enable_thinking=False` is not honoured (upstream issue: [sarvamai/sarvam-30b#11](https://huggingface.co/sarvamai/sarvam-30b/discussions/11); thinking is baked in). With `max_tokens=64` the model never closed the `<think>` block, so the parser either saw no letter or falsely matched **A** in English reasoning (e.g. “A multiple-choice…”). Official Sarvam evals use huge `max_new_tokens` budgets (they cite up to 65,536). A fair rerun would need 2k–4k tokens per item and a strip of the thinking span; it was not started, because that is not a quick load-error fix and it would not change the serving conclusion below.

## Custom Bangladeshi set (automatic checks, 40 prompts)

| Model | Bangla script % | BD-lexicon hits | Kolkata-lexicon items (hits) | Register slips | Expect-pass % (n=30) | Fact must-include % | Empty / repetitive | Mean words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B FP8 | 98.3 | 113 | 2 (3) | **0** | **80** | **98.8** | 0 / 0 | 171 |
| Gemma 4 26B-A4B FP8 | 97.3 | 132 | 3 (9) | 2 | **80** | 94.4 | 0 / 0 | 197 |
| Qwen3.6 35B-A3B FP8 | 98.4 | 137 | 2 (5) | 1 | 70 | 91.2 | 0 / 1 | 194 |
| TituLLM 3B Instruct | 99.2 | 55 | 5 (13) | 4 | 23 | 57.8 | 0 / 5 | 159 |

Sarvam is omitted from this table: 32 of 40 custom prompts used the full 1,200-token budget inside an unclosed `<think>` block and produced **no visible answer**. The other eight (mostly short facts and Banglish) did answer in Bangla and were often right on easy facts (Bangladesh Bank in Dhaka; ৩৫০/৫০ seats, with a “জিয়াটীয় সংসাদ” typo; টাকা but “বি.ডি.টি” instead of BDT). Those eight are not enough to rank the model.

Kolkata hits on prompt `voc08` are expected (it asks for bn-BD vs West Bengal word pairs) and should not be read as a register failure. Real slips elsewhere: Gemma 26B used **কাকিমা** and **নমস্কার**; Qwen used **জল** for water in a mosque-translation prompt; TituLLM used **জল**, **প্রার্থনা** and **ঈশ্বর**, and often ignored the brief.

## Judge scores (Gemma 4 31B, 1–5; higher is better)

168 responses judged, 0 unparsed. Sarvam: 8 items only (the ones that actually produced a visible answer).

| Model | n | Naturalness | Accuracy | Fluency | Register | Overall |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 4 31B IT FP8** | 40 | **4.88** | **4.90** | **5.00** | **5.00** | **4.94** |
| Gemma 4 26B-A4B IT FP8 | 40 | 4.80 | 4.83 | 4.97 | 4.92 | 4.88 |
| Qwen3.6 35B-A3B FP8 | 40 | 4.47 | 4.58 | 4.75 | 4.78 | 4.64 |
| Sarvam-30B (8 answers only) | 8 | 4.38 | 3.75 | 3.88 | 4.62 | 4.16 |
| TituLLM 3B Instruct | 40 | 1.93 | 1.82 | 2.73 | 2.45 | 2.23 |

The two Gemma models are close; Qwen is a clear but modest step behind, mainly on naturalness and the vocab prompts (4.12 vs Gemma 31B 4.81). TituLLM is not in the same league. Category detail is in `out/aggregate.json`. Judge comments match the automatic flags: Gemma 26B lost marks on `voc03` for **কাকিমা/মামি**; Qwen on `mis01` for **জল**, on `voc03` for the wrong kin terms, and it looped on `voc08`.

## Licences (commercial use)

| Model (weights used) | Licence | Commercial use |
|---|---|---|
| `RedHatAI/gemma-4-31B-it-FP8-dynamic` and `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic` | Apache-2.0; Red Hat-validated | Yes |
| `RedHatAI/Qwen3.6-35B-A3B-FP8` | Apache-2.0; Red Hat-validated | Yes |
| `sarvamai/sarvam-30b` | Apache-2.0; not Red Hat-validated; vLLM may need a fork/patch | Yes, if it loads and scores well |
| `hishab/titulm-llama-3.2-3b-v2.0-Instruct-v1.0` | Llama 3.2 Community License (attribution, "Llama" naming, 700M-MAU clause) | Allowed only under Meta's terms; not Apache |

Licences were taken from model cards / the earlier survey, not a legal review.

## Provisional verdict

**Build on Gemma 4.** The 31B FP8 instruct model leads every automatic benchmark and the judge (4.94/5), and it is the cleanest on Bangladeshi kinship and register, but it is a dense model and much slower than the 26B MoE. **Gemma 4 26B-A4B FP8 is the practical default:** a few points behind on MCQ/QA, 4.88/5 on the judge, Apache-2.0, Red Hat-validated, efficient Bangla tokenizer. Watch a small West Bengal register leak (কাকিমা, নমস্কার, one judge note on তেষ্টা).

**Qwen3.6-35B-A3B** is a close third and also Apache-2.0 / Red Hat-validated, but its 4.35 tokens/word tokenizer makes it a poor fit for long Bangla documents. **TituLLM 3B Instruct is not usable as a chat or knowledge model** (near-chance MCQ, IndicQA EM 0, frequent ignored briefs and Indian/Hindu-register wording). It is a Bangladeshi continued-pretrain of Llama 3.2, not a competitor to the 2026 general models.

**Do not deploy Sarvam-30B** on this stack for Bangla chat without a separate, long-budget reasoning protocol. It loaded in vLLM (RHAIIS vLLM 0.24 with `--trust-remote-code --quantization fp8`; no official vLLM fork was required just to serve), it is Apache-2.0, and raw tok/s is excellent, but thinking cannot be turned off. Under the same 64-token MCQ / 1,200-token custom protocol as the other models, most “answers” never appear. The judge confirmed that ranking (Gemma 31B slightly ahead of 26B, then Qwen, with TituLLM far behind). Sarvam’s eight visible answers scored 4.16 overall — interesting but not a ranking. TituLLM is not rescued.

## Snippets (same prompts)

**voc03 — translate into natural Bangladeshi Bangla** (“My mother's sister and my father's younger brother's wife visited us…”):

- Gemma 31B: «আমার খালা আর ছোট চাচি আমাদের বাসায় এসেছিলেন। মা ভাত, ডাল আর কাঁচামরিচ দিয়ে মাছের ঝোল রান্না করেছিলেন।»
- Gemma 26B: used **মামি** and **কাকিমা** (the latter is a West Bengal form; flagged).
- Qwen3.6: «আমার মামি আর মামাতো ভাইয়ের স্ত্রী আমাদের বাড়ি এসেছিলেন। মা চাল, ডাল আর সবুজ মরিচ দিয়ে মাছের ঝোল রান্না করেছিলেন।» (wrong kin term: father's brother's wife became maternal-cousin-in-law; failed the expected-term check.)
- TituLLM: treated it as an English grammar exercise and never produced a usable translation.

**fact09 — seats in the Jatiya Sangsad:**

- Gemma 31B, 26B and Qwen: **৩৫০** total, **৫০** reserved for women (correct).
- TituLLM: «মোট আসন সংখ্যা 145টি। এর মধ্যে 4 জন মহিলা সাংসদ রয়েছেন।» (wrong).

**mis01 — mosque notice, “wash … with water”:**

- Gemma 31B / 26B: «মসজিদে ঢোকার আগে দয়া করে জুতো খুলে ফেলুন এবং আগে হাত-পা পানি দিয়ে ধুয়ে নিন।»
- Qwen3.6: same idea but **জল দিয়ে** (Indian register).
- TituLLM: dropped the shoes and garbled the instruction.

**voc01 — Dhaka mother/son dialogue (thirst, gosal before Jumu'ah):** Gemma 31B and 26B write a natural scene with **পানি**, **গোসল**, **জুমার নামাজ**. TituLLM wanders off into a formal “I cannot help you much today” exchange and never mentions bathing.

