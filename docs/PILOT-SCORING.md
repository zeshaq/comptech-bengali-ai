# Counting printed pages and numeric errors

The [offline scorer](../eval/pilot_score.py) implements the count-based
part of the [pilot proposal](ACCEPTANCE.md). It cannot authorize a
release. It assumes a separate verifier has checked the original input,
geometry provenance, model and crop versions, limits, real Gateway usage
and all caller-visible decisions. Establish those facts before converting
an evaluation run into this schema. Never infer a review notice from a
low score, an internal exception or a missing result.

In [36 scripted cases through Gateway and Reader](../results/READER-PILOT90.md),
the adapter refused six lossy conversions. Preserve a conflicting
line transcript in Reader's own scorer. Record the caller-visible
warning separately from a transport failure. A warning on just the
digits can leave a newly added sign uncovered. Fractions, Roman
numerals and an attached minus also require explicit agreement on
the meaning of a numeric error.

## Private inputs

Use two sealed UTF-8 JSONL files. One object per page, no comments, no
blank records, no duplicate keys. Freeze reference and document IDs,
reference fields and the complete roster before inference. Seal the
observations independently before scoring. IDs never appear in the
aggregate output. Changes to a roster or a subset require new pins.

| Reference property | Meaning |
| --- | --- |
| `id`, `document` | Opaque nonempty strings. Page IDs are unique. Keep related source pages together under one document. |
| `kind` | `printed`, `blank` or `unsupported`. Only printed pages carry positive references. |
| `width`, `height` | Positive integers in original pixel coordinates. |
| `lines` | Ordered array. At least one line on a printed page. Empty on controls. |
| `fields` | Array of disjoint, ordered groups of consecutive zero-based word indices in page order. Include every numeric word exactly once. Include all constituents, units, signs and punctuation for each annotated field. Empty on controls. |

| Observation property | Meaning |
| --- | --- |
| `id` | The exact roster ID. Extra or duplicate IDs invalidate the input. |
| `lines` | Every emitted line and word in order, before any review or correction. |
| `page_state` | `auto`, `review` or `failure`. Only the latter two establish page-wide coverage. |
| `field_states`, `output_states` | Sparse objects indexed by field or predicted word, respectively. Use canonical zero-based decimal keys on disk, integer keys in Python, and values `review` or `failure`. An empty map means no scoped notice. |

Each line has `poly` and a nonempty ordered `words` array. A word has
`poly`, `text` and `before`. Use ordered convex polygons without a
repeated closing vertex. Coordinates are original pixel edges within the
closed image bounds. Token text has no whitespace. An empty predicted
token is a located omission. Record the precise spaces or tabs preceding
each token within the line in `before`. The first word has an empty
separator. See the [invented cases](../eval/pilot_cases.py) for inputs.

## Rules

* A missing observation receives zero correct words or pages. Its
  numeric omissions have no visible coverage. Explicit failure also
  costs every reference word on that page. A malformed record stops
  scoring. Resolve the source discrepancy or account for the failed
  response under the frozen procedure. Never drop a reference.
* Assign original polygons [independently of text](../eval/pilot_geometry.py).
  Maximize cardinality at IoU ≥ 0.5, then total IoU with exact arithmetic,
  then choose the smallest ordered tuple of (prediction, reference)
  index pairs. Match lines and words separately. Also link regions with
  intersection at least half the smaller area to detect numeric splits,
  merges and duplicates. Secondary links never earn word credit.
* Word correctness uses literal NFC, retaining case, punctuation, signs
  and scripts. Exact pages require all words and lines in order, correct
  membership and separators, no extras, no numeric error and no notice.
  A notice on part of a reference field removes automatic credit for
  every matched constituent. Only a whole-field notice, whole-page
  notice or full coverage of each member can protect the complete
  field. A separately emitted fragment needs its own coverage.
* The [numeric audit](../eval/numeric_safety.py) counts fields and extra
  outputs separately. Causes can overlap. Never add them to obtain the
  number of incidents. A changed sign at a label edge, an unmarked
  member of a partially referred number or ambiguous bidirectional
  order can fail safety even on a literal word match. Explicitly label
  accounting parentheses and multiword fields. These checks cannot
  discover every semantic relationship.
* Pool printed counts and report the fractions as percentages. Resample
  sorted printed document groups with replacement 5,000 times with
  Python Random(7201) and report nearest-rank 95% limits. Count any
  undefined draws. Blank and unsupported controls have separate counts
  and contribute to the overall silent-error veto. Report language,
  quality, layout, format and source strata using a separately locked
  mapping and the same page records.

## Reproduction

Run locally with four trusted inputs. The CLI emits aggregate JSON only.

```sh
python3 -B eval/pilot_score.py "$REF" "$OBS" \
  --references-sha256 "$REF_SHA256" --predictions-sha256 "$OBS_SHA256"
python3 -B -m unittest discover -s eval -p 'test_pilot*.py'
python3 -B -m unittest discover -s eval -p 'test_numeric_safety.py'
```

The 32 independently enumerated printed fixtures give 62 reference
words, 63 outputs, 54 matches, 41 raw and 34 automatic hits, 53
automatic predictions, nine extras, four exact pages and 17 silent
pages. One of the four additional controls contributes another silent
page. These are deliberately difficult **software tests**. They give
no estimate of reading quality. A separate review exercised 4,608
notice and omission combinations, 1,024 rectangular tie cases and
synthetic 500-page boundaries. It exposed missed superscript and
subscript polarity marks. The regression suite checks both sides of
a field, including heavy and compatibility variants.
