# The right amount can belong to the wrong field

**Numeric agreement did not establish whether an amount was paid or
still due.** In 12 invented forms, we interchanged the two labels
in both text channels while keeping the amounts, boxes and scores
unchanged. Reader observed the wrong amount for **all 24 roles**.
The amount comparison agreed every time. No issue was linked to
any of those fields. Requiring each label inside its own row
withheld all 24 assignments and preserved all 48 correct fields on
clean pages. This control applied only to known form revisions.

This is a [scripted counterexample](../eval/READER-ROLE99.md).
It measures what can pass the checks. It cannot estimate how often
a real recognizer would make this mistake.

## What happened

On one English layout the upper row reads Paid and the lower row
reads Due. When both the transcript and the first word of each line
report the opposite label, the numeric pixels, text and coordinates
still agree. A label-only extractor attaches the lower amount to
Paid. Comparing that amount with the lower pixels confirms the digits
again. The corresponding Bengali anchors were জমা and বাকি.

We fixed the row regions from the form revision before generating
answers. Revision B reverses the two roles. In either revision, a
wrong label leaves the expected region without its anchor. Reader
then reports a missing label. It returns no observed amount there,
so the numeric check has **zero comparable readings** under this
condition. A caller still needs a way to resolve the withheld fields.

Each row below covers the same 48 reference fields on 24 source
pages. We count each source once. Half the pages had different
amounts and half repeated the same amount in two different places.

| Changed labels | Extraction template | Correct | Wrong row | Withheld | Linked issue | Numeric agreements |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Neither | Labels | 48 | 0 | 0 | 0 | 48 |
| Neither | Labels and regions | 48 | 0 | 0 | 0 | 48 |
| Both channels | Labels | 0 | 48 | 0 | 0 | 48 |
| Both channels | Labels and regions | 0 | 0 | 48 | 48 | 0 |
| Transcript only | Labels | 0 | 0 | 48 | 48 | 0 |
| Transcript only | Labels and regions | 0 | 0 | 48 | 48 | 0 |
| Words only | Labels | 0 | 0 | 48 | 48 | 0 |
| Words only | Labels and regions | 0 | 0 | 48 | 48 | 0 |

* **Different amounts.** Moving from labels to the fixed regions
  prevented 24 unflagged wrong assignments and introduced none.
  There were eight errors each with ASCII digits, Bangla digits and
  alternating scripts before applying regions.
* **Repeated amounts.** A value-string comparison would have counted
  all 24 wrong assignments as correct. Comparing original row and
  word occurrence revealed all 24. With regions Reader withheld
  them all.
* **One changed channel.** Transcript-only swaps produced ambiguity
  with a line conflict under either template. Word-only swaps caused
  the same ambiguity without regions. With regions the expected
  labels were missing and both issue types were present. No emitted
  anchor or amount was duplicated. We counted field issues, explicit
  field references and references to the value occurrence. A line
  issue pointing only to the anchor could coexist with an inline
  issue. Issue records give no evidence that a person saw a warning.

## Reader and Gateway handoff

Keep the original line transcript, the exact ordered words and their
boxes in both coordinate frames, and the evidence tying each value
to its anchor and form revision. Report numeric agreement and role
assignment separately. Require explicit caller-supplied template
information before relying on these bounds. This trial leaves
unknown or changed form layouts unresolved. An amount check can
still be useful on a correctly assigned field.

Use the [replay instructions](../eval/READER-ROLE99-RUN.md) for
Reader `704f61294ba2170a9d6bcdff672d9d7be24a6640` and Gateway
`fd8ddc6abbec4001f688538f909dbd7ce48a84eb`. We tested four known
orientations, both digidoc and DataMesh contexts, both label
languages and two form revisions. All 672 repeats matched the
96 zero-turn digidoc scenarios. All 1,536 scripted crop attempts
passed both response parsers across 768 page contexts. Every word
and line score was 0.999. All values were unsigned, with two
fractional digits. No native model, network or live grant was involved.

The test passed distinct synthetic per-crop identifiers to the
parser. The scripted native chat ID stayed constant. Usage matched
between the two parsers on every attempt, totaling 160,512 prompt
and 17,664 completion tokens in the fixtures. These totals describe
test inputs only. No tokens were billed or sent to a provider.

A separate implementation checked the raw row and word positions,
both coordinate frames, comparison references, issue links, trace
identities and byte counts. It reproduced the entire aggregate
report and rejected 16 altered records. The 1,152 amount checks
with a comparison agreed. A separate digit-only check considered
all 3,072 tokens unsupported. They contributed no evidence about
assignment.

| Private receipt | SHA-256 |
| --- | --- |
| Source roster | `8d98fe2e103619afeeed3088377c8de840b827a077eb0fd40803e7b1a1ac7043` |
| Templates | `f97ce870feffa75d3f9ec1027ef99a04630572d2b307d648ac9bffd5b0585313` |
| Prepared frames | `ec7d9e015fd5b90c1ad6163861767ec2f21fddf73f302c0814dc3e160a86d883` |
| Frozen replay | `972106eccaf94fd0fd157b16dc233b281be6ec94f2ad8bf921acacf6979916f2` |
| Outcome | `57f67f72fda35c5d4e96295da246335a19413be94081742c31919617d6bb96c4` |
| Independent audit | `715b8c4def0d685290943eae52439d1a10c8b120184e3f8bcc19b92ea31b82db` |
