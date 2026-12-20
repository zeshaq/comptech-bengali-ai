# Real 119 protocol · can Muse Glimmer 1.5 read real Bangla scans?

Written on 20 December 2026 before Muse Glimmer 1.5 read any real scan.
This is a development comparison on pages already used for development.
It cannot qualify a model and is not the proposed
[pilot test](../docs/ACCEPTANCE.md).

## Question

[Real 118](REAL118.md) found the printed PaddleOCR base clearly better than
`syllable-27` on real scans, but its licence keeps it lab only. Muse
Glimmer 1.5 is a general 30B image and text model under Apache 2.0. Its
card gives no Bangla or text-reading result. Does it read the same crops
about as well as the base?

## Fixed

| Item | Choice |
| --- | --- |
| Crops | Real 118's 2,459 line crops from 91 development pages, same manifest. The 39 test books stay closed. |
| Model | Meta's own 4-bit GGUF release with its image projector, pinned by revision and SHA-256. No drafter. The result describes this compressed version only. |
| Engine | Official llama.cpp CUDA container b13499, pinned by digest, which contains the merged 1.5 image support. Two L40S cards, one server each with eight slots, no network. |
| Call | One crop per call, temperature 0, seed 42, at most 1,024 new tokens including private reasoning, reasoning effort `low`, the lowest offered. |
| Prompt | "OCR this single line of printed Bangla and English. Return only the characters you see, in order. Do not translate, correct or explain. Copy Bengali digits (০-৯) as Bengali digits and English digits (0-9) as English digits." |
| Scorer | `eval/real118.py`, unchanged. The stored readings of the other three models are reused. |
| Reads | One. A crashed run may resume its unread crops. No prompt or setting changes afterwards. |

If the generated lines show that the engine or model cannot return plain
Bangla text at all, stop and report that.

## Lines, against the base's 18,898 of 20,206 words, 253 of 298 numbers and 1,288 extra words

| Outcome | Needs | Next step to propose |
| --- | --- | --- |
| Competitive | Words within two points (at least 18,494), numbers at least 247, and at most 2,576 extra words | A test on pages no model can have seen, then Gateway checks and word positions. |
| Promising | Not competitive, but clearly better than `syllable-27` by Real 118's three conditions | Consider fine-tuning on licensed scans. |
| Neither | Anything else | Drop it for reading scans. |

Extra words matter here because a general model can write fluent text
that is not on the page. Speed is reported, not scored. The model may
have seen these books in training, as may the others.

## Settled on generated lines, before any real crop

The first trial used the planned 256-token limit and the model's default
effort. Nearly every answer was empty, because private reasoning used the
whole limit and cannot be switched off. The effort and limit above replace
that plan. Two prompts then read the same 14 clean generated lines, the
part of a 24-line sample that fitted the time allowed. Each read 13 lines
exactly, 50 of 51 words and all 10 numbers. The one that used fewer tokens
was kept. Batched slots and a second card were added for time. They can
change a few answers through rounding, and apply to every crop alike.
