# What the two printed-page scorers count differently

**Keep the full Reader result when scoring numeric safety.** Of 36
scripted scenarios, six lost evidence when translated to the Bengali
AI word ledger. The adapter refused those translations. Of the 30
that transferred, the scorers disagreed on whether the page had an
unflagged numeric problem in three cases. All three triggered the
Bengali AI check only.

The [replay](../eval/reader_pilot_replay.py) exercised one invented
four-line printed page in four orientations. It passed each scenario
through both caller contexts, digidoc and DataMesh, for 288 page
exercises. The 1,152 simulated crop attempts include deliberate
rejections and one page-size failure per context. The same hand counts
held in every turn and context. These are software checks on one page.
They give no estimate of OCR quality or error prevalence.

## Decisions for Reader and Gateway

1. Retain the line transcript alongside the ordered positioned words.
   A number present only in the transcript can survive both response
   parsers. Reconstructing the line from words erases the claim.
2. Keep rejection, caller-visible warnings and delivered content as
   separate records. A bad fourth crop discards the first three
   readings. A rejected page without a visible warning leaves four
   numeric omissions uncovered.
3. Report field events and extra words separately. A duplicated box
   can create both an extra word and a split link in one ledger.
   Adding those counts would charge one error twice.
4. Resolve the coverage of detached signs and the definition of a
   numeric token before aligning acceptance reports. Keep both
   readings of the evidence until the caller policy is agreed.

## Reader outcomes

Reader accepted 26 of the 36 scripted responses in each rotation
and context. That includes a change in digit script, a lost leading
zero, an omitted decimal point and a surplus number only in the line
text. The hand ledger counts each one. The complete page with a
nonbreaking space replacing a regular one retained all nine word
matches but lost exact-page credit.

The [adapter](../eval/reader_pilot_projection.py) checks source pixels,
transcript, script, scores and both coordinate frames before mapping the
word evidence. It never constructs an alternative transcript to make
the score agree. The six refused cases stay in the Reader denominators.

| Reason to keep Reader's representation | Cases | Outcome |
| --- | ---: | --- |
| Number only in line text | 3 | The number counted as an extra. No warning or a warning on the first word alone left it uncovered. A full-line warning covered it. |
| Partial-area warning | 1 | Losing a single column of coverage withheld the word but left its wrong-script reading uncovered. |
| Warning on an omitted word | 1 | Reader kept the missing field and its full warning. There was no matching emitted word to carry a notice in this adapter. |
| Space inside one numeric word | 1 | Reader recorded a split and an extra line claim. The other representation requires separate tokens. |

We tested one-to-one region notices on identical boxes only. The
adapter refuses ambiguous scopes. It has no authority to assume that
a human saw a warning. All visible notices here were explicit test
inputs.

## Differences on transferred records

Each of the 30 transferred cases retains all nine reference words
and four numeric fields. Both ledgers recorded a failed page when
the wrong member of a tied pair of boxes won the geometry assignment.
Both caught the extra number when a numeric token replaced an ordinary
word. The following cases need separate interpretation.

| Scripted change | Reader | Bengali AI |
| --- | --- | --- |
| Fraction or Roman numeral in place of a Latin label | Neither produced a numeric incident. Reader tests for digits. | Both were silent extra numeric words. The scorer checks for any Unicode numeric character. |
| Minus appended to a label before a code | No numeric incident. | One silent field and a stray boundary fragment. |
| Duplicate correct number and its box | One extra numeric word. The original field remained correct. | One extra numeric word and one split field. The secondary overlap link includes the duplicate. |
| Split price | One split field. | One split field and an unmatched numeric word. |
| Two adjacent values merged | Two affected fields. | Two affected fields and an unmatched numeric word. |

The fraction, Roman numeral and attached minus account for the three
**silent-page disagreements**. A silent page here means at least one
numeric problem without a corresponding visible warning. Both scorers
already denied the incorrect words and complete-page credit in these
three cases. They agreed on the silent-page result in the other 27.

A separate test replaced an ordinary word before a code with a
detached plus sign. Reader treated both word boxes as part of the
faulty field. Bengali AI tracked the sign as a separate fragment.
Without a warning, both found a silent error. Covering both boxes
prevented automatic delivery of either and covered the error in both
systems. A one-sided warning produced different counts.

| Explicit notice | Reader delivered / correct | Bengali AI delivered / correct | Silent page, both |
| --- | ---: | ---: | --- |
| None | 9 / 8 | 9 / 8 | Yes |
| Sign only | 7 / 7 | 8 / 8 | Yes |
| Digits only | 7 / 7 | 8 / 7 | Yes |
| Both boxes | 7 / 7 | 7 / 7 | No |

## Simulated transport and usage

The [local transport](../eval/reader_pilot_transport.py) exercised
Gateway's strict decoder, completion validation and response builder.
The in-memory response then went through Reader's HTTP reply parser,
header checks, content checks and inverse rotation. A process-wide
socket ban guarded the replay. No web service, credential, model,
real usage measurement or external call was involved. This test
begins on the response path. The two caller labels separate test IDs.
They do not test request grants, signatures or authentication.
The [signed exercise](READER-BODY-PROBE.md) covers those separately.

| Per caller and rotation | Pages | What remained after the fourth crop |
| --- | ---: | --- |
| All four accepted | 26 | Ordered lines with positioned words and four usage records |
| Invalid model or token total | 2 | No fourth verified usage |
| Simulated refusal | 1 | No fourth verified usage |
| Repeated ID or wrong revision | 2 | Fourth usage verified by Gateway only |
| Stale crop version twice, plain text or duplicate JSON property | 4 | Fourth usage verified on both sides, no partial reading |
| Page reply budget exceeded | 1 | Fourth usage verified by Gateway only |

Only one of the two stale-version cases had an explicit page warning.
All ten failed pages had zero positioned words. The overflow label
comes from the harness's byte accounting. Reader itself rejects an
invalid reply. The cumulative limit is 256 KiB. In a separate
boundary test, the exact limit passed and one extra byte failed.
The transport retained the seen-ID set for the entire test, while
the actual Reader client checks for repeats within a page. The
1,152 simulated attempts registered 1,128 distinct synthetic IDs.

The scripted usage totals below are for **one** caller and orientation.
Native and Reader counts overlap. They must never be added for billing.

| Parser stage | Verified tuples / 144 | Prompt | Completion | Total |
| --- | ---: | ---: | ---: | ---: |
| Gateway | 141 | 15,690 | 1,758 | 17,448 |
| Reader | 138 | 15,324 | 1,716 | 17,040 |

## Reproduction

Use the [local drill dependencies](reader-gateway.md#reproduce)
with Python 3.12.3, h11 0.16.0, httpx 0.28.1 and Starlette 1.3.1.
Use system Python with Pillow 10.2.0, RAQM and the pinned Noto Sans
and Noto Sans Bengali fonts for the [test sheet](../eval/reader_pilot_sheet.py).
Pipe it directly into the isolated drill environment. Only the exact
invented artifact is accepted. The source allowlist checks 24 Reader
and 15 Gateway Git blobs before import. No uncommitted changes from
either worktree enter the exercise.

```sh
set -euCo pipefail
umask 077
"$DRILL" -IB eval/test_reader_pilot_transport.py
python3 -IB eval/test_reader_pilot_replay.py
python3 -IB eval/reader_pilot_sheet.py | "$DRILL" -IB eval/reader_pilot_replay.py \
  --reader "$READER" --gateway "$GATEWAY" > "$PRIVATE/new-report.json"
sha256sum "$PRIVATE/new-report.json"
```

The two dependency environments with cryptography 50.0.0 and 50.0.2
produced identical report bytes. An independent check bypassed the
projection, re-created all four PNG orientations and 52 rectangles,
and checked 144 Reader and 120 Bengali AI records against both
issuer contexts. All 24 transport and projection tests passed.

| Artifact | Revision or SHA-256 |
| --- | --- |
| Bengali AI replay | `34f9af8` |
| Reader | `704f61294ba2170a9d6bcdff672d9d7be24a6640` |
| Gateway | `fd8ddc6abbec4001f688538f909dbd7ce48a84eb` |
| Test sheet | `ed8770c60599ec41f46939296ae2f9d8b7d1a8fd14f3806dcc4617ca562476c5` |
| Aggregate report | `982a1164e83a332f11165d4aa031eca8c3ab00f33840ba5cfc6e98edd76557c3` |
