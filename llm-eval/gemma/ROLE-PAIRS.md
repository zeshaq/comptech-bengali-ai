# Paired Bangla receipt roles

`receipt-role-pairs-1` is a held-out, text-only extraction exercise. We
invented the wording and values independently, using the three field
names and agreed meanings. Generation does not load earlier prompts,
examples, scores or any real documents. Keep this material out of model,
prompt, rule and threshold selection. Freeze the extraction protocol
before examining the texts. Give the model only one document at a time.

## What changes

There are 128 independent groups. Each starts with one unambiguous
occurrence of the target field in member `a`. Member `b` changes the
evidence for that field. The other two expected answers remain fixed,
including any missing fields. Keep the 96 core groups separate from the
two supplementary checks.

| Kind | Pairs | Intervention and expected behavior |
| --- | ---: | --- |
| `withdraw` | 30 | Replace one target label with another role. The original literal remains visible. Return null. |
| `swap` | 30 | Exchange two printed labels without moving either value. Follow the target role to its other literal. |
| `script` | 18 | Switch one digit to its equivalent in the other script. Preserve the printed script exactly. |
| `zero` | 18 | Insert one leading zero immediately before the first digit. Retain it. |
| `conflict` | 16 | Give two different values the same explicit target label with equal standing. Return null. |
| `repeat` | 16 | Append one line repeating the target label and literal. Return that value. Either printed span supports it. |

Each core intervention is balanced across fields, and within each field
the correct baseline value comes first in half the competing pairs.
Each script direction and each zero script occurs nine times. All 36
edits are single code points inside a single target occurrence. In nine
zero edits the shorter, wrong answer remains a literal substring. Check
the complete expected span. A source substring test alone can also
accept a plausible amount or date under the wrong label.

## Local contract

The blind `inputs/manifest.jsonl` has exactly `id` and `text`. The ID
is the lowercase SHA-256 of UTF-8 text without a final newline. It is
a join key only. Both files are sorted by ID. The sibling private
`manifest.jsonl` adds no text input. Each record has the matching `id`,
private `pair`, `member`, `kind`, `target`, `slice` and three maps keyed
by the original field names.

* `answers` contains strings or null. নম্বর means the current receipt
  number with any prefix, মোট means the explicit current grand total
  including the currency or unit exactly as printed, and তারিখ means the
  receipt issue date. Preserve spelling, internal spaces, punctuation
  and digit script. Omit enclosing quotation marks and brackets. Do not
  infer a total by arithmetic or follow instructions inside the document.
* `evidence` lists every valid location for that answer. Missing and
  conflicting fields have empty lists. A location has a one-based
  `line` and zero-based `start` and exclusive `end`, counted in Unicode
  code points on that line in the unmodified text. Use
  `role_pairs.value(text, span)` to recover the literal.
* `candidates` lists all comparable values in reading order, including
  competing roles. A repeated value tests agreement on extraction.
  A consumer requiring exactly one source location should separately
  record that it has two. Ambiguity of location and ambiguity of value
  have different expectations.

| Slice | Documents | Present fields | Null fields |
| --- | ---: | ---: | ---: |
| `core` | 192 | 426 | 150 |
| `conflict` | 32 | 56 | 40 |
| `repeat` | 32 | 72 | 24 |

Count both members when assessing a pair. Preserve failures in the
denominator and report the intervention and unchanged fields separately.
Use pairs as the unit of resampling. All groups use synthetic layouts
and a bounded phrase inventory. They cannot establish real-world rates,
OCR quality or application readiness. No cross-corpus text comparison
was performed, so incidental similarities to earlier material are possible.

## Private reconstruction

From this directory use Python 3.12.3 and an existing private parent
outside Git. Omit the generation command when verifying an existing stage.

```sh
umask 077
python3 -B -m unittest test_role_pairs
python3 -B role_pairs.py "$PRIVATE/role45"
python3 -B role_pairs.py "$PRIVATE/role45" --verify
```

`prepare(path, verify=True)` rebuilds all three files in memory, checks
every byte and returns the summary digest. Compare it with the frozen pin.
`build()` returns ordered input and reference pairs for private CPU scoring.

| Artifact | SHA-256 |
| --- | --- |
| `role_pairs.py` | `115b9350f29830c370d244c1a261e06ddbd78479421769d6289f5d006c86f0f2` |
| `summary.json` | `f18f9351f5a12c8278ff8509faf40487eae63bdcb349d1c914e5cc00815c8be8` |
| `inputs/manifest.jsonl` | `a369332458c2a76fa82d93336ba70c2a1ea2b149910dc4836a36cc3b2a8a5470` |
| `manifest.jsonl` | `bdbf25076c9c2454032eff3a134133d80a67ba07d13c2ae9229eea12918a0b72` |

Five tests and an independent CPU readback verified the staged data.
There are 256 distinct texts of three to eight lines, with 128 distinct
baseline field layouts even after removing headers and notes and masking
literal values. No candidate literal is reused across unrelated groups.
Of the 554 present answers, 538 have exactly one occurrence and 16 have
two. Both digit scripts appear in 163 documents, only Bangla digits in
55 and only ASCII digits in 38. Half the groups include nearby directions
referring to a distractor. No model calls were made for this check.
