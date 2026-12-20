# Real 119 · Muse Glimmer 1.5 is promising on real Bangla scans

**Promising, not competitive.** Meta's 4-bit Muse Glimmer 1.5, with no
Bangla training from us, read 18,620 of 20,206 words (92.15%) on the 91
development pages of real books. The printed PaddleOCR base read 93.53%.
Muse met the word and extra-word lines fixed in advance and missed the
number line, with 228 of 298 against the 247 needed. It is clearly better
than the frozen `syllable-27` by all three Real 118 conditions.

The [protocol](REAL119-PROTOCOL.md) says what follows: consider fine-tuning
it on licensed scans. Unlike the PaddleOCR models it is released under
Apache 2.0. Nothing is released and no route changes.

This is development evidence on six books. The 39 test books were not
opened.

## Four readers, the same 2,459 line crops

| Reader | Words read | Numbers read | Characters matched | Extra words | Extra numbers | Pages with every number right and none added |
| --- | --- | --- | --- | --- | --- | --- |
| `syllable-27` | 15,606 (77.23%) | 214 of 298 | 92,934 of 103,501 | 4,255 | 314 | 18 of 91 |
| PaddleOCR v1 | 18,345 (90.79%) | 163 of 298 | 97,720 | 2,519 | 132 | 17 of 91 |
| PaddleOCR base | 18,898 (93.53%) | 253 of 298 | 98,754 | 1,288 | 20 | 47 of 91 |
| Muse Glimmer 1.5, 4-bit | 18,620 (92.15%) | 228 of 298 | 98,458 | 1,486 | 57 | 29 of 91 |

| Competitive needs | Line | Muse | Met |
| --- | --- | --- | --- |
| Words | at least 18,494 | 18,620 | Yes |
| Numbers | at least 247 | 228 | No |
| Extra words | at most 2,576 | 1,486 | Yes |

| Book | Base words | Muse words | Base numbers | Muse numbers |
| --- | --- | --- | --- | --- |
| 1 | 4,337 of 4,574 | 4,306 | 5 of 23 | 4 |
| 2 | 3,160 of 3,215 | 3,094 | 8 of 19 | 7 |
| 3 | 1,547 of 1,604 | 1,525 | 33 of 40 | 27 |
| 4 | 685 of 1,317 | 670 | 0 of 4 | 0 |
| 5 | 5,121 of 5,334 | 5,015 | 155 of 160 | 140 |
| 6 | 4,048 of 4,162 | 4,010 | 52 of 52 | 50 |

## Looked at after the result

* **Digit script does not explain the numbers.** Treating both scripts as
  equal leaves Muse at 228 and moves the base to 262. One sampled page
  number, ১৮৪, came back as `১b8`.
* **It leaves pictures alone.** Muse returned nothing for 180 crops. All 14
  inspected were pieces of drawings with no text. The base wrote
  something on every one of the 180, a single token on 160 of them. Filling Muse's blanks with the
  base's answers would not add one correct word or number.
* **It did not run on.** No answer reached the token limit.

## Limits

* This is the 4-bit release at the lowest reasoning effort, with one
  prompt. Full precision may differ, and nothing here measures it.
* Muse may have seen these books in training, as may the base. Pages known
  to be unseen are still needed.
* It returns no word positions, and the Gateway checks have not been run.
* Only 298 numbers were scored. Several page numbers were missed by both
  readers.
* It took 1,257 seconds on two L40S cards with 16 requests in flight, about
  two lines a second. The base read about four a second on one card, one
  line at a time.
* The prompt trial was small: 14 clean generated lines, 13 exact.

## Reproduction

Crops, readings and scores stay outside Git. The read ran once, without
interruption.

| Item | Pin |
| --- | --- |
| Model repository revision | `916bf4e6737f6e99751310a7d4c569f21da516aa` |
| Model file | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Image projector | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| Engine image | `ghcr.io/ggml-org/llama.cpp@sha256:be3d4d956db624268f4d5cbe265b699a2b24c0c23e3fb24e578dcae5b06c89d5` |
| Reader `eval/vision_lines.py` | `6f819eedf1e1cd33dff55f3c11d2ca252a50ad4a9b6c12d44ebac6747380def5` |
| Scorer `eval/real118.py` | `11b3691f263e9b7e0d76d513a17c7f8c731daeed0eea347ad51254f7ccfe18d7` |
| Protocol | `ff536a53de96b981c359edcabd846d57ae03375445417cb9dc44ca480f600997` |
| Private readings | `ce7e6214b6c940bca2ed53405d80bc33a411e22bf968f6cf7a9c620a9c4d1c35` |
| Private score | `efade68b4fc5decf0c9b028bd7c43124156e0070b39affb08219e6d367ba987f` |
