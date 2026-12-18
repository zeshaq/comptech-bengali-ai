# Replaying the invented role panel

Use the [frozen study](READER-ROLE99.md), local Reader and Gateway clones
with the study 90 and 92 revisions, and the offline study 90 interpreter.
Python 3.12.3 must have h11 0.16.0, httpx 0.28.1 and Starlette 1.3.1.
The script appends the system package path for Pillow 10.2.0 with RAQM.
It verifies the Noto fonts and source digests, uses only local Git blobs
and forbids sockets. The checks exercise scripted replies. They establish
no model compatibility, service permission or caller-visible warnings.

Use a fresh owner-only directory outside Git. Tests use the two default
clone paths below. All generated files stay private.

~~~sh
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
DRILL="$L/reader-pilot-transport/venv/bin/python"
READER="$HOME/comptech-document-reader"
GATEWAY="$HOME/comptech-ai-gateway"
WORK=$(mktemp -d "$L/role99.XXXXXX")
"$DRILL" -IB eval/test_reader_role99.py
PIN=$("$DRILL" -IB eval/reader_role99.py collect "$READER" "$GATEWAY" "$WORK/raw")
printf '%s\n' "$PIN"
"$DRILL" -IB eval/reader_role99.py score "$WORK/raw" "$PIN" "$WORK/report.json"
~~~

The collector first verifies the separate source, template and frame
hashes. The two decimal amounts are 42.75 and 68.31. Equal-value pages
repeat 42.75. Alternation starts in ASCII and skips the decimal point.
Revision A puts Paid above Due. Revision B reverses the rows. Bounds are
the top and bottom 64 rows of the 320 by 128 upright copy.

The receipt binds the exact scripts, the 24 sources, all 96 frames and the
768 private observations. These include raw scripted native replies,
validated usage, placed lines, and the two complete review results.
Crop versions stay fixed within a frame. The study 90 parser sees
distinct synthetic call IDs. No requests are sent or authenticated.

The [scorer](reader_role99_metrics.py) compares each presentation to the
zero-turn digidoc context after verifying both frames. Disagreement
suppresses the pooled primary and decision. Reference counts then describe
only that context. Keys combine relationship, condition and template.
The condition named `both` swaps the two anchors in both text channels.
Each paired change tracks the original value row. A lost wrong assignment
counts as prevented even if the value was withheld. Empty amount comparison
denominators are explicit. An anchor-only issue may coexist with a separate
inline field issue. Neither count identifies any caller action.
