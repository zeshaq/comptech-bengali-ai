# Paired printed receipt diagnostic

## Frozen design · 17 December 2026

Use 96 invented Bangla receipts to separate transcription errors from
field extraction errors. Compare the same fixed extractors on the exact
source and on the ordered OCR reading. Keep all examples and results out
of training, tuning, prompt choice and model selection. These clean crops
provide no evidence about page detection or photographed receipts.

The [text generator](../eval/receipt_pages_text.py) creates 48 pairs in
a complete cross of three focal fields, four interventions and four
print styles. Pair members A and B differ in exactly one word on one
line. The remaining seven lines reuse identical PNGs. A single word edit
can change several code points in a role label. A digit edit preserves
its script and changes one decimal digit.

| Intervention | A to B | Expected effect | Pairs |
| --- | --- | --- | ---: |
| `value` | Edit one digit in the requested value | Only the focal answer changes | 12 |
| `role` | Replace the role label while retaining the printed value | Only the focal answer becomes null | 12 |
| `distractor` | Edit one digit of a different value while the focal field is present | All three answers stay fixed | 12 |
| `absent` | Edit one digit of a different value while the focal field is absent | The focal answer stays null and both other answers stay fixed | 12 |

Sixty receipts contain all three requested fields. Each field has 42
Bengali-digit answers, 42 ASCII-digit answers and 12 nulls. Receipt numbers
start with zero. Total amounts preserve the printed currency and separators.
The four currency placements or units occur 21 times each among the
84 totals. Read dates literally. No date conversion, arithmetic or text
repair is part of the reference.

## Roles and duplicate values

Use the unchanged [EXTRACT prompt and FIELDS](../llm-eval/gemma/cases.py).
Each non-null answer occurs exactly once as a literal source substring.
Only the following three role tags designate requested fields.

| Bengali key | Requested role | Other printed roles excluded from this field |
| --- | --- | --- |
| নম্বর | `receipt_number` | `membership` identifies a member, `order` an order and `reference` a separate reference |
| মোট | `grand_total` | `deposit` is a deposit or advance. `notebook_price` and `pen_price` are unit prices |
| তারিখ | `issue_date` | `coupon_date` refers to the coupon. `ink_expiry` and `glue_expiry` are product expiry dates |

Every receipt includes a shop heading, three requested or substitute
roles, an order number, a notebook price, an ink expiry date and an
extra distractor outside the focal field. This last line repeats label
words for a number, unit price or expiry date under a different role.
In 48 receipts it repeats the corresponding distractor value exactly.
The other 48 use a distinct value. This contrast stays fixed within
pairs. Report both groups. No requested value is duplicated.

## Frozen crops

The [renderer](../eval/receipt_pages.py) uses Noto Sans and Serif Bengali
and Latin faces in `sans-regular`, `serif-regular`, `sans-bold` and
`serif-bold` styles. Each style occurs on 24 receipts. Render each
word with RAQM, measure every changed pixel against the uniform paper
and verify the tight ink rectangles on the assembled line. Pair members
share a baseline and reserved word slots. Unchanged word boxes and pixels
keep their original positions. Pixel differences must lie inside the
union of the old and new boxes of the edited word.

The 432 distinct grayscale PNGs have 1,670 words. Widths range from 273 to
756 pixels and heights from 58 to 89. The 768 ordered line occurrences
cover 2,976 word occurrences. Read each distinct crop once. Reuse all
336 shared readings when reconstructing both documents in a pair.
These observations are dependent. Compare paired changes and report the
distinct-crop and document denominators separately.

An opaque hash comparison found no complete NFC line or PNG match among
81,645 earlier strings and 96,128 PNGs across training, development,
supplemental training and the [independent printed test](PRINTED-EVIDENCE.md).
Words and shorter fragments may recur. Only digest inventories from the
earlier splits were read.

## Reproduction and private files

Use Python 3.12, Pillow 10.2.0, FreeType 2.13.2, RAQM 0.10.1 and
`fc-query` with the eight local font files pinned by the generator.
Use an owner-only destination outside Git. The staging command requires
a fresh path. Verification renders in memory and compares every byte.

```sh
umask 077
python3 -B -m unittest discover -s eval -p test_receipt_pages.py
python3 -B eval/receipt_pages.py "$LEDGER_ROOT" --stage "$NEW_PATH"
python3 -B eval/receipt_pages.py "$LEDGER_ROOT" --verify "$NEW_PATH"
```

* Only `inputs/` goes to [blind OCR](../finetune/printed_words/read_scratch.py).
  Its manifest holds PNG digests as IDs, filenames, checksums and dimensions,
  sorted by digest. No receipt order, roles or text accompany these inputs.
* `refs.jsonl` follows that same order with a full `label` and ordered
  `words` containing `text` and `box`. Boxes use half-open original crop
  coordinates `[x0,y0,x1,y1]`.
* `receipts.jsonl` keeps pairs contiguous, A then B. Join the eight
  `lines` IDs in their listed order with a single newline between labels
  to reproduce `source`. Parallel `roles` give the ASCII role tag and
  a Bengali `field` key only for requested values. `first:stop` selects
  value words within the crop. `start:end` selects Python code points in
  the entire source. Both are zero-based and half-open. The heading has
  null offsets. `changed_line` and `changed_word` are zero-based.
  `reference` keys and `focus` use the Bengali field names. `duplicate`
  marks the repeated distractor group. Keep these annotations local.
  Re-establish spans in OCR text independently.
* `metadata.json` records script and font hashes, split counts and all
  manifest digests. `alphabet_sha256` covers the 145 recognizer characters.
  `line_alphabet_sha256` also includes the space. `labels.sha256` and
  `images.sha256` list sorted complete-line and PNG digests.

| Private artifact | SHA-256 |
| --- | --- |
| Blind manifest | `d8ef75dd42c971ac5f597a4ba4af2a3141fe92d420d55ff3018eba1e4efb13a1` |
| Line references | `defd64d20a688af6ed790f6531d00115fd5c034723c9d11ef069bc1b0be2b7d2` |
| Receipt references | `024cb44177a9a99bc652bea82298e54b9befc93841afd17fa0e52f656a158d18` |
| Metadata | `905fec500343b0dfbcf1f9af5be22e2b813cdfd63d4f2fed91c330076a87171a` |
