"""Offline numeric safety audit of one page. No matching, model or routing decisions.

audit(refs, fields, predictions, matches, *, line_matches, page_state,
      field_states=None, output_states=None, links=None) returns integer counters.
coverage(...) accepts the same arguments and returns local boolean masks.

Use lists or tuples in original reading order, with zero-based indices throughout.

* refs and predictions contain exactly {"text": str, "line": int, "before": str}.
  Each side numbers its nonempty lines densely from zero. before is the literal
  separator before this word within the line (horizontal spaces or tabs, possibly
  empty), always empty for the first word on a line. Keep punctuation in tokens.
  A token contains no whitespace. An empty prediction means a located omission.
  Empty lists, including a blank page or a missing response, are valid.
  Literal matching retains joiners and all other formatting. For boundary
  risk only, skip empty tokens and ignore formatting and nonspacing marks
  when looking for the next visible sign on the same line. All intervening
  separators count. Changed standalone dashes and changed plus/minus signs
  on a separated label edge are conservatively unsafe. Ordinary separated
  label colons are context. Explicit bidi controls make visual order on a
  numeric line ambiguous, so that line needs coverage even on a literal hit.
* fields is a list of ordered, nonoverlapping, consecutive reference index groups.
  Annotate a complete field, including its letters, sign, units, punctuation and
  other word pieces, before examining any prediction. Include every Unicode
  numeric token exactly once. Each group must contain at least one number.
* matches and line_matches are (prediction_index, reference_index) pairs from
  independent frozen one-to-one original-page geometry assignments. Supply
  ALL matches, including ordinary text. No text-dependent reassignment. The
  calling scorer owns polygon validation, IoU >= 0.5 and deterministic ties.
* Optional links gives all significant intersecting word pairs in the same
  orientation, INCLUDING every primary match. Freeze the intersection rule
  before the trial. Include alternate fragments, duplicates and merged regions,
  never incidental edge contact. These links can reveal structural errors but
  cannot earn matches. Without links, a miss or a wrong reading still fails,
  but the topology of a split or merge cannot always be established.
* page_state is "auto", "review" or "failure". field_states and output_states
  are sparse dicts mapping field slots and prediction indices respectively to
  "review" or "failure". Omitted entries default to automatic delivery.
  Only use proven caller-visible, pre-delivery notices from the locked policy.
  A failed internal call or low confidence alone provides no coverage. A page
  with no delivered words and no visible notice must be passed as auto with
  predictions=[]. The caller checks roster completeness,
  source versions, evidence and the notice-to-scope binding independently.

Count each affected reference field once. Diagnostic flags overlap. Also count
extra numeric output words and risky nonnumeric fragments separately. These are
exposures and can refer to the same incident. A silent_pages count above
zero rejects the numeric criterion. Zero alone grants no eligibility. Keep these
aggregate counters separate from local coverage masks and from reviewed results.
"""
from collections import defaultdict
from itertools import groupby, takewhile
from typing import NamedTuple
import unicodedata as ud


class Coverage(NamedTuple):
    """True means a review/failure notice removes automatic credit.

    references and predictions are per word. fields marks ANY referral on a
    member. fully_covered_fields requires the page, the field, or every member
    via its own matched output. A missing member needs page or field coverage.
    A field notice covers exactly its own references and primary matches. It
    cannot cover an unmatched output. Nonfield words use only page coverage
    and their own primary output's state. No coverage spreads through links.
    """

    references: tuple[bool, ...]
    predictions: tuple[bool, ...]
    fields: tuple[bool, ...]
    fully_covered_fields: tuple[bool, ...]


class _Word(NamedTuple):
    text: str
    line: int
    before: str


class _Page(NamedTuple):
    refs: tuple
    fields: tuple
    predictions: tuple
    targets: tuple
    outputs: tuple
    lines: tuple
    links: tuple
    coverage: Coverage


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sequence(a):
    _require(type(a) in (list, tuple), "Expected an ordered list or tuple")
    return a


def _index(x, n):
    return type(x) is int and 0 <= x < n


def _numeric(s):
    return any(c.isnumeric() for c in s)


def _words(rows, reference):
    words = []
    prev = -1
    for row in _sequence(rows):
        _require(type(row) is dict and row.keys() == {"text", "line", "before"}, "Invalid word schema")
        text, line, before = row["text"], row["line"], row["before"]
        _require(type(line) is int and line >= 0 and line in (prev, prev+1), "Invalid line order")
        _require(type(before) is str and (line == prev or not before)
                 and all(c == "\t" or ud.category(c) == "Zs" for c in before), "Invalid separator")
        _require(type(text) is str and (text or not reference)
                 and not any(c.isspace() or ud.category(c) in ("Cc", "Cs") for c in text),
                 "Invalid word text")
        words.append(_Word(ud.normalize("NFC", text), line, before))
        prev = line
    return tuple(words)


def _pairs(pairs, n, m):
    result = []
    for pair in _sequence(pairs):
        _require(len(_sequence(pair)) == 2 and _index(pair[0], n) and _index(pair[1], m),
                 "Invalid geometry pair")
        result.append(tuple(pair))
    _require(len(result) == len(set(result)), "Repeated geometry pair")
    return tuple(result)


def _assignment(pairs, n, m):
    forward, reverse = [None]*n, [None]*m
    for j, i in pairs:
        _require(forward[j] is None and reverse[i] is None, "Expected one-to-one assignment")
        forward[j], reverse[i] = i, j
    return tuple(forward), tuple(reverse)


def _notices(states, n):
    if states is None:
        return {}
    _require(type(states) is dict and all(_index(i, n) and type(s) is str and s in ("review", "failure")
                                         for i, s in states.items()), "Invalid notice scope or state")
    return states


def _prepare(refs, fields, predictions, matches, line_matches, page_state, field_states, output_states, links):
    refs, preds = _words(refs, True), _words(predictions, False)
    groups = tuple(tuple(_sequence(g)) for g in _sequence(fields))
    owner = {}
    previous = -1
    for k, group in enumerate(groups):
        _require(group and all(_index(i, len(refs)) for i in group) and group[0] > previous
                 and all(b == a+1 for a, b in zip(group, group[1:])), "Invalid numeric field membership")
        _require(any(_numeric(refs[i].text) for i in group), "A numeric field requires a number")
        owner.update(dict.fromkeys(group, k))
        previous = group[-1]
    _require(all(i in owner or not _numeric(w.text) for i, w in enumerate(refs)),
             "Unannotated numeric reference")
    n, m = len(preds), len(refs)
    pairs = _pairs(matches, n, m)
    targets, outputs = _assignment(pairs, n, m)
    nlines = preds[-1].line+1 if preds else 0
    mlines = refs[-1].line+1 if refs else 0
    lines, _ = _assignment(_pairs(line_matches, nlines, mlines), nlines, mlines)
    edges = pairs if links is None else _pairs(links, n, m)
    _require(set(pairs) <= set(edges), "Significant links omit a match")
    _require(type(page_state) is str and page_state in ("auto", "review", "failure"), "Invalid page state")
    fs, ps = _notices(field_states, len(groups)), _notices(output_states, n)
    blocked = page_state != "auto"
    rmask = tuple(blocked or owner.get(i) in fs or j in ps for i, j in enumerate(outputs))
    pmask = tuple(blocked or j in ps or owner.get(i) in fs for j, i in enumerate(targets))
    masks = Coverage(rmask, pmask, tuple(any(rmask[i] for i in g) for g in groups),
                     tuple(all(rmask[i] for i in g) for g in groups))
    return _Page(refs, groups, preds, targets, outputs, lines, edges, masks)


def coverage(refs, fields, predictions, matches, *, line_matches, page_state,
             field_states=None, output_states=None, links=None):
    """Per-word and per-field masks in input order. Never infer a notice."""
    return _prepare(refs, fields, predictions, matches, line_matches, page_state,
                    field_states, output_states, links).coverage


def _inverted(mapping):
    """All endpoints of at least one inversion, even for repeated identical values."""
    bad = set()
    for sign in (1, -1):
        extreme = None
        for j in range(len(mapping))[::sign]:
            if mapping[j] is None:
                continue
            value = sign*mapping[j]
            if extreme is not None and value < extreme:
                bad.add(j)
            else:
                extreme = value
    return bad


# Include superscript, subscript, small and fullwidth forms without
# compatibility folding any of the text used for credit.
_POLARITY = frozenset("+-−±∓﹢﹣＋－‐‑‒–—―⁺⁻₊₋➕➖\ufb29")
_SIGNS = _POLARITY | frozenset("()（）")
_MARKS = frozenset(".,٫٬，．")
_BOUNDARY = _SIGNS | _MARKS | frozenset(":/%٪﹪％‰‱৳$€£₹")
_BIDI = frozenset("\u061c\u200e\u200f") | frozenset(map(chr, (*range(0x202a, 0x202f), *range(0x2066, 0x2070))))
_FILLERS = frozenset("\u115f\u1160\u2800\u3164\uffa0")


def _member(c, symbols):
    """Classify one symbol conservatively. Keep the original code point when comparing."""
    return c in symbols or ud.normalize("NFKC", c) in symbols


def _ascii(s):
    return "".join(str(ud.decimal(c)) if c.isdecimal() else c for c in s)


def _prefixes(text):
    """Count zero padding on each decimal run, reserving one digit for all-zero runs."""
    for decimal, chunk in groupby(_ascii(text), str.isdecimal):
        if decimal:
            v = "".join(chunk)
            yield len(v) - len(v.lstrip("0") or "0")


def _text_flags(expected, actual):
    """Only compare aligned characters directly. Diagnostic folding never earns credit."""
    if expected == actual:
        return set()
    flags = {"text"}
    a, b = " ".join(expected), " ".join(actual)
    if _ascii(a) == _ascii(b):
        flags.add("script_only")

    def symbols(tokens, cls):
        return [(j, k, c) for j, token in enumerate(tokens) for k, c in enumerate(token) if _member(c, cls)]

    if [ud.decimal(c) for c in a if c.isdecimal()] != [ud.decimal(c) for c in b if c.isdecimal()]:
        flags.add("decimal_sequence")
    for cls, name in ((_SIGNS, "sign"), (_MARKS, "decimal_mark")):
        if symbols(expected, cls) != symbols(actual, cls):
            flags.add(name)
    old, new = tuple(_prefixes(a)), tuple(_prefixes(b))
    if len(old) == len(new):
        if any(i > j for i, j in zip(old, new)):
            flags.add("zero_loss")
        if any(i < j for i, j in zip(old, new)):
            flags.add("zero_gain")
    for x, y in zip(expected, actual, strict=True):
        if len(x) != len(y):
            continue
        for c, d in zip(x, y):
            if c == d:
                continue
            if c.isdecimal() and d.isdecimal():
                if ord(c)-ud.decimal(c) != ord(d)-ud.decimal(d):
                    flags.add("script_change")
            elif c.isalpha() and d.isnumeric():
                flags.add("letter_to_digit")
            elif c.isnumeric() and d.isalpha():
                flags.add("digit_to_letter")
            elif c.isalpha() and d.isalpha():
                flags.add("letter_change")
    return flags


def _neighbors(words):
    """Visible neighbors on each side, in linear time even for long blank runs.

    This projection is only for recognizing hazards outside a field. It never
    changes a word, correspondence, separator or score inside that field.
    """
    result = {}
    for step in (-1, 1):
        neighbor = None
        for i in range(len(words))[::-step]:
            word = words[i]
            if neighbor is not None and words[neighbor].line != word.line:
                neighbor = None
            if neighbor is not None:
                attached = attached and not words[max(i, i+step)].before
                result[i, step] = neighbor, attached, edge if attached else separated

            # Cf includes joiners and zero-width space. Mn includes variation
            # selectors and combining grapheme joiner. A mark alone must not
            # block detection of a sign on the other side of an empty region.
            visible = "".join(c for c in word.text if ud.category(c) not in ("Cf", "Mn", "Me")
                              and c not in _FILLERS)
            if not visible:
                continue
            neighbor, attached = i, True
            edge = "".join(takewhile(lambda c: _member(c, _BOUNDARY), visible[::step]))
            # Treat a changed polarity at a label edge as ambiguous even
            # when separated by spaces. A colon in "Total:" alone is not.
            separated = edge if len(edge) == len(visible) or any(_member(c, _POLARITY) for c in edge) else ""
    return result


def _boundary(p, i, j, step, owners, fragments, ref_edges, pred_edges):
    """Catch adjacent sign insertions and attachment changes outside annotated edges."""
    a, attached, symbol = ref_edges.get((i, step), (None, False, ""))
    b, now, mark = pred_edges.get((j, step), (None, False, ""))
    # A sign belonging to a separate annotated field is that field's concern.
    # Joining the two fields still invalidates both, independent of the sign.
    if a in owners:
        symbol = ""
    if b is not None and p.targets[b] in owners:
        mark = ""
    same = b is not None and a is not None and p.targets[b] == a
    changed = symbol != mark or attached != now or (not same and (now or attached))
    if changed and b is not None and (now or mark):
        fragments.add(b)
    return changed


_FLAGS = (
    "missing", "empty", "text", "script_only", "script_change", "sign", "decimal_mark",
    "zero_loss", "zero_gain", "decimal_sequence", "letter_to_digit", "digit_to_letter", "letter_change",
    "line", "order", "separator", "nonconsecutive", "boundary", "bidi", "split", "merge",
)


def _field_events(p, fragments):
    """Report errors on their reference fields, retaining secondary exposure evidence."""
    if not p.fields:
        return
    owners = {i for g in p.fields for i in g}
    ref_edges, pred_edges = _neighbors(p.refs), _neighbors(p.predictions)
    ref_bidi = {w.line for w in p.refs if _BIDI.intersection(w.text)}
    pred_bidi = {w.line for w in p.predictions if _BIDI.intersection(w.text)}
    by_ref, by_output = defaultdict(list), defaultdict(list)
    for j, i in p.links:
        by_ref[i].append(j)
        by_output[j].append(i)
    reversed_words, reversed_lines = _inverted(p.targets), _inverted(p.lines)
    for group in p.fields:
        flags, actual = set(), []
        last = None
        for i in group:
            j = p.outputs[i]
            if p.refs[i].line in ref_bidi or (j is not None and p.predictions[j].line in pred_bidi):
                flags.add("bidi")
            if len(by_ref[i]) > 1:
                flags.add("split")
            for other in by_ref[i]:
                if len(by_output[other]) > 1:
                    flags.add("merge")
                target = p.targets[other]
                if target is None or not group[0] <= target <= group[-1]:
                    fragments.add(other)
            if j is None:
                flags.add("missing")
                actual.append("")
                last = None
                continue
            word = p.predictions[j]
            actual.append(word.text)
            if not word.text:
                flags.add("empty")
            if p.lines[word.line] != p.refs[i].line:
                flags.add("line")
            if j in reversed_words or word.line in reversed_lines:
                flags.add("order")
            if last is not None:
                if last+1 != j:
                    flags.add("nonconsecutive")
                    # Without inversions these intervals are disjoint. With an
                    # inversion, rely on the order flag and direct spatial links.
                    if last not in reversed_words and j not in reversed_words:
                        fragments.update(range(last+1, j))
                if word.before != p.refs[i].before:
                    flags.add("separator")
            last = j
        for i, step in ((group[0], -1), (group[-1], 1)):
            if p.outputs[i] is not None and _boundary(
                    p, i, p.outputs[i], step, owners, fragments, ref_edges, pred_edges):
                flags.add("boundary")
        text = _text_flags([p.refs[i].text for i in group], actual)
        if flags:
            text.discard("script_only")
        yield flags | text


def audit(refs, fields, predictions, matches, *, line_matches, page_state,
          field_states=None, output_states=None, links=None):
    """One page of aggregate counts. Sum counts only over distinct source pages.

    Raw exact requires all members, literal NFC text, internal separators,
    original line ownership and order, and no indicated partition error. An
    inversion against any matched anchor or a changed attachment or neighboring
    sign/mark at a field edge is unsafe, even if digits appear correct.

    A raw field error is silent unless fully covered. Proposed convention
    requiring caller agreement treats every partial notice as unsafe.
    Even with a perfect raw read, withholding just the sign can leave the
    caller with an automatic amount. silent_fields counts the union once,
    so it can exceed raw_error_fields. Partial fields earn no automatic credit.

    An extra numeric word is one containing a Unicode number with no primary
    match to a numeric token. Count risky nonnumeric fragments independently
    when attached at a changed edge, inserted between members or linked to
    a field outside their primary ownership. They need their own coverage.
    A field containing two numbers is still one annotation. Never interpret
    extra word counts as a parse of unannotated output into monetary values.

    raw_*_fields and silent_*_fields by cause overlap. Zero diagnostics compare
    padding of corresponding decimal runs only when the run counts agree.
    decimal_sequence compares ordered decimal digits, preserving zeros and
    folding script. Sign and decimal-mark flags include moved punctuation.
    Script and letter substitutions use equal-length corresponding tokens.
    Script-only requires the entire field to agree after decimal folding.
    Claims of split or merge topology require caller-supplied spatial links.
    """
    p = _prepare(refs, fields, predictions, matches, line_matches, page_state,
                 field_states, output_states, links)
    masks = p.coverage
    count = dict(pages=1, auto_pages=int(page_state == "auto"), review_pages=int(page_state == "review"),
                 failure_pages=int(page_state == "failure"), pages_with_links=int(links is not None),
                 references=len(p.refs), predictions=len(p.predictions),
                 matched=sum(i is not None for i in p.targets), fields=len(p.fields),
                 referred_references=sum(masks.references), referred_predictions=sum(masks.predictions),
                 referred_fields=sum(masks.fields), fully_covered_fields=sum(masks.fully_covered_fields),
                 partial_fields=sum(masks.fields)-sum(masks.fully_covered_fields),
                 automatic_fields=len(p.fields)-sum(masks.fields), automatic_exact_fields=0,
                 raw_exact_fields=0, raw_error_fields=0, silent_fields=0)
    count["silent_partial_fields"] = count["partial_fields"]
    for scope, states in (("field", field_states), ("output", output_states)):
        for state in ("review", "failure"):
            count[scope+"_"+state+"_notices"] = sum(x == state for x in (states or {}).values())
    for cause in _FLAGS:
        count["raw_"+cause+"_fields"] = count["silent_"+cause+"_fields"] = 0
    fragments = set()
    for k, flags in enumerate(_field_events(p, fragments)):
        silent = bool(flags or masks.fields[k]) and not masks.fully_covered_fields[k]
        count["silent_fields"] += silent
        if not flags:
            count["raw_exact_fields"] += 1
            count["automatic_exact_fields"] += not masks.fields[k]
            continue
        count["raw_error_fields"] += 1
        for name in flags:
            count["raw_"+name+"_fields"] += 1
            count["silent_"+name+"_fields"] += silent

    extra = {j for j, i in enumerate(p.targets) if _numeric(p.predictions[j].text)
             and (i is None or not _numeric(p.refs[i].text))}
    stray = {j for j in fragments if p.predictions[j].text and not _numeric(p.predictions[j].text)}
    for name, indices in (("extra_numeric_words", extra),
                          ("unmatched_numeric_words", {j for j in extra if p.targets[j] is None}),
                          ("invented_numeric_words", {j for j in extra if p.targets[j] is not None}),
                          ("stray_fragments", stray)):
        count["raw_"+name] = len(indices)
        count["silent_"+name] = sum(not masks.predictions[j] for j in indices)
    count["raw_error_pages"] = int(bool(count["raw_error_fields"] or extra or stray))
    count["silent_pages"] = int(bool(count["silent_fields"] or count["silent_extra_numeric_words"]
                                     or count["silent_stray_fragments"]))
    return count
