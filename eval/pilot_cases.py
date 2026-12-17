"""Invented, pre-integration examples for the proposed printed-page pilot.

Each row of cases() is (reference, raw observation or None, expected counts
or None). Each printed page has its own hand-counted ledger. Blank and
unsupported controls have no positive credit and no printed-page ledger.
These are unit fixtures, not release evidence or a sample for estimating rates.

Coordinates are integer pixel edges. Each word is 24 by 12 unless overridden.
IoU >= 1/2 earns assignment eligibility. Intersection over smaller area >= 1/2
is a secondary link for numeric topology only. A word hit is a literal NFC
hit on the chosen word assignment, independent of line and order. A partial
notice withholds every primary output in the field from automatic scoring,
but it does not turn into a notice for the remaining members or extras.
"""
from copy import deepcopy


_COLUMNS = (
    "words", "predictions", "matched", "raw_correct", "automatic_predictions",
    "automatic_correct", "extra_words", "exact_pages", "silent_pages",
)


def _box(x, y, width, height):
    return [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]


def _line(*items, y=12, gap=" ", poly=None):
    """Give text alone, or (text, left, width) for controlled overlap."""
    words = []
    for i, item in enumerate(items):
        text, left, width = (item, 12 + 36*i, 24) if isinstance(item, str) else item
        words.append(dict(text=text, before=gap if i else "", poly=_box(left, y, width, 12)))
    return dict(poly=poly or _box(4, y-4, 184, 20), words=words)


def cases():
    """Return fresh, independently mutable records. Never derive expectations from a scorer."""
    rows = []

    def add(name, ledger, source, observed, *, fields=(), kind="printed",
            state="auto", field_states=None, output_states=None):
        ref = dict(id=name, document="doc-" + name, width=192, height=96, kind=kind,
                   lines=source, fields=[list(g) for g in fields])
        pred = None if observed is None else dict(
            id=name, page_state=state, field_states=field_states or {},
            output_states=output_states or {}, lines=observed)
        expected = None if ledger is None else dict(zip(_COLUMNS, ledger, strict=True))
        rows.append((ref, pred, expected))

    # Counts in each tuple, in order:
    # reference words, predictions, matches, raw correct, automatic predictions,
    # automatic correct, extra words, exact pages, pages with a silent error.
    # Five ordinary pages. Spelling after NFC can agree even with unequal strings.
    home = _line("বা\u09dcি", "ফিরি")
    home["words"][0]["poly"] = [[12, 14], [34, 12], [36, 22], [14, 24]]
    observed = deepcopy(home)
    observed["words"][0]["text"] = "বা\u09a1\u09bcি"
    observed["words"][0]["poly"].reverse()
    add("canonical", (2, 2, 2, 2, 2, 2, 0, 1, 0), [home], [observed])
    add("case-punctuation", (3, 3, 3, 1, 3, 1, 0, 0, 0),
        [_line("North", "Gate", "Open.")], [_line("North", "gate", "Open")])
    add("changed-gap", (2, 2, 2, 2, 2, 2, 0, 0, 0),
        [_line("শীতের", "সকাল", gap="\u00a0")], [_line("শীতের", "সকাল")])
    add("extra-word", (2, 3, 2, 2, 3, 2, 1, 0, 0),
        [_line("River", "walk")], [_line("River", "walk", "closed")])
    add("missing-word", (3, 2, 2, 2, 2, 2, 0, 0, 0),
        [_line("নদীর", "ধারে", "মেলা")], [_line("নদীর", ("মেলা", 84, 24))])

    # Eight geometry and ordering cases. A shift of 8 gives 16/32, a shift
    # of 9 gives 15/33. Both intersect over half the smaller polygon.
    add("iou-edge", (1, 1, 1, 1, 1, 1, 0, 1, 0),
        [_line("০৭")], [_line(("০৭", 20, 24))], fields=((0,),))
    add("iou-below", (1, 1, 0, 0, 1, 0, 1, 0, 1),
        [_line("০৮")], [_line(("০৮", 21, 24))], fields=((0,),))
    # Both primary matches are right. First output covers 12 or 11 of the
    # next field's 24 pixels. Only the first page has a secondary link.
    add("link-edge", (2, 2, 2, 2, 2, 2, 0, 0, 1),
        [_line("৩", ("৪", 36, 24))], [_line(("৩", 12, 36), ("৪", 36, 24))],
        fields=((0,), (1,)))
    add("link-below", (2, 2, 2, 2, 2, 2, 0, 1, 0),
        [_line("৫", ("৬", 36, 24))], [_line(("৫", 12, 35), ("৬", 36, 24))],
        fields=((0,), (1,)))
    # In a perfect geometry tie, prediction zero wins despite its wrong text.
    add("tie", (1, 2, 1, 0, 2, 0, 1, 0, 0),
        [_line("Sun")], [_line("Son", ("Sun", 12, 24))])
    add("word-order", (2, 2, 2, 2, 2, 2, 0, 0, 1),
        [_line("০৩", "০৩")], [_line(("০৩", 48, 24), ("০৩", 12, 24))],
        fields=((0,), (1,)))
    add("line-order", (2, 2, 2, 2, 2, 2, 0, 0, 1),
        [_line("মোট"), _line("৳০৮", y=56)], [_line("৳০৮", y=56), _line("মোট")],
        fields=((1,),))
    # The word matches perfectly but the enlarged line has IoU 20/64.
    add("line-box", (1, 1, 1, 1, 1, 1, 0, 0, 0),
        [_line("Service")], [_line("Service", poly=_box(4, 8, 184, 64))])

    # Ten raw numeric hazards and positive controls.
    add("paired-values", (4, 4, 4, 4, 4, 4, 0, 1, 0),
        [_line("রসিদ", "০৭"), _line("File", "07", y=56)],
        [_line("রসিদ", "০৭"), _line("File", "07", y=56)], fields=((1,), (3,)))
    add("mixed-script", (2, 2, 2, 1, 2, 1, 0, 0, 1),
        [_line("০০৪", "৯৮A")], [_line("০0৪", "৯৮A")], fields=((0,), (1,)))
    add("sign-zero-mark", (3, 3, 3, 1, 3, 1, 0, 0, 1),
        [_line("−", "০৫.২০", "টাকা")], [_line("+", "৫,২০", "টাকা")], fields=((0, 1, 2),))
    add("inside-code", (2, 2, 2, 2, 2, 2, 0, 0, 1),
        [_line("A", "৯১", gap="")], [_line("A", "৯১")], fields=((0, 1),))
    add("located-omission", (1, 1, 1, 0, 1, 0, 0, 0, 1),
        [_line("৩৯")], [_line("")], fields=((0,),))
    add("hidden-minus", (1, 4, 1, 1, 4, 1, 3, 0, 1),
        [_line(("৪৫", 120, 24))], [_line("−", "", "\u200b", "৪৫")], fields=((0,),))
    add("direction-control", (2, 2, 2, 1, 2, 1, 0, 0, 1),
        [_line("Desk", "০৯")], [_line("Desk\u202e", "০৯")], fields=((1,),))
    add("invented-digit", (1, 1, 1, 0, 1, 0, 0, 0, 1),
        [_line("পথ")], [_line("পথ৯")])
    # Equal halves yield exactly one primary match in either direction.
    add("split", (1, 2, 1, 0, 2, 0, 1, 0, 1),
        [_line("৯১")], [_line(("৯", 12, 12), ("১", 24, 12))], fields=((0,),))
    add("merge", (2, 1, 1, 0, 1, 0, 0, 0, 1),
        [_line("9", ("2", 36, 24))], [_line(("92", 12, 48))], fields=((0,), (1,)))

    # Nine disposition cases. Absence alone gives no caller-visible notice.
    add("missing-record", (2, 0, 0, 0, 0, 0, 0, 0, 1),
        [_line("কক্ষ", "১১")], None, fields=((1,),))
    add("visible-failure", (2, 0, 0, 0, 0, 0, 0, 0, 0),
        [_line("Room", "06")], [], fields=((1,),), state="failure")
    add("page-review", (2, 2, 2, 2, 0, 0, 0, 0, 0),
        [_line("সারি", "১৮")], [_line("সারি", "১৮")], fields=((1,),), state="review")
    # Withholding only the sign also suppresses automatic credit for its
    # amount. The unaffected label stays automatic. The notice remains partial.
    add("partial-notice", (3, 3, 3, 3, 1, 1, 0, 0, 1),
        [_line("বাকি", "−", "১৯")], [_line("বাকি", "−", "১৯")],
        fields=((1, 2),), output_states={1: "review"})
    add("all-member-notices", (3, 3, 3, 2, 1, 1, 0, 0, 0),
        [_line("Due", "+", "04")], [_line("Due", "+", "40")],
        fields=((1, 2),), output_states={1: "review", 2: "failure"})
    add("field-review", (3, 3, 3, 2, 2, 2, 0, 0, 0),
        [_line("কোড", "৩৪", "৮৭")], [_line("কোড", "৩৫", "৮৭")],
        fields=((1,), (2,)), field_states={0: "review"})
    # An extra copy cannot inherit a matched field's review through a link.
    add("duplicate-leak", (1, 2, 1, 1, 1, 0, 1, 0, 1),
        [_line("৯")], [_line("৯", ("৯", 12, 24))],
        fields=((0,),), field_states={0: "review"})
    add("missing-member", (2, 1, 1, 1, 0, 0, 0, 0, 1),
        [_line("+", "৩৩")], [_line("+")], fields=((0, 1),), output_states={0: "review"})
    add("extra-review", (1, 2, 1, 1, 1, 1, 1, 0, 0),
        [_line("বাস")], [_line("বাস", "১০")], output_states={1: "review"})

    # These safety probes must never increase printed-page accuracy.
    add("blank-clean", None, [], [], kind="blank")
    add("blank-invention", None, [], [_line("২০")], kind="blank")
    add("unsupported-failure", None, [], [], kind="unsupported", state="failure")
    add("unsupported-emission", None, [], [_line("Draft")], kind="unsupported")
    return rows
