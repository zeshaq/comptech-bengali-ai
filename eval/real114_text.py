"""Counts from a page's transcript and reading, with no model, files or network."""

import unicodedata
from difflib import SequenceMatcher

MARKS = "।॥,.;:!?()[]{}\"'“”‘’-–—…"


def tokens(text):
    """Split text into NFC-normalised pieces with mark runs stripped off the ends."""
    out = []
    for piece in unicodedata.normalize("NFC", text).split():
        if all(ch in MARKS for ch in piece):
            out.append(piece)
            continue
        start = 0
        while start < len(piece) and piece[start] in MARKS:
            start += 1
        end = len(piece)
        while end > start and piece[end - 1] in MARKS:
            end -= 1
        out.extend(run for run in (piece[:start], piece[start:end], piece[end:]) if run)
    return out


def kind(token):
    """Classify a token as mark, number or word."""
    if all(ch in MARKS for ch in token):
        return "mark"
    if any(ch.isdecimal() for ch in token):
        return "number"
    return "word"


def matched(reference, reading):
    """Which reference tokens lie in a matching block, and the unmatched reading tokens."""
    kept, used = [False] * len(reference), [False] * len(reading)
    blocks = SequenceMatcher(None, reference, reading, autojunk=False).get_matching_blocks()
    for a, b, size in blocks:
        for k in range(size):
            kept[a + k] = used[b + k] = True
    return kept, [word for word, hit in zip(reading, used) if not hit]


def page(reference_lines, reading_lines):
    """Count a page's words, numbers and marks and how much of each the reading matched."""
    ref = [tok for line in reference_lines for tok in tokens(line)]
    got = [tok for line in reading_lines for tok in tokens(line)]
    kept, extra = matched(ref, got)
    kinds = [kind(tok) for tok in ref]
    a, b = "".join(ref), "".join(got)
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    numbers = kinds.count("number")
    numbers_read = sum(hit for hit, k in zip(kept, kinds) if hit and k == "number")
    extra_numbers = sum(1 for tok in extra if kind(tok) == "number")
    return {
        "words": kinds.count("word"),
        "numbers": numbers,
        "marks": kinds.count("mark"),
        "words_read": sum(hit for hit, k in zip(kept, kinds) if hit and k == "word"),
        "numbers_read": numbers_read,
        "marks_read": sum(hit for hit, k in zip(kept, kinds) if hit and k == "mark"),
        "extra_words": sum(1 for tok in extra if kind(tok) == "word"),
        "extra_numbers": extra_numbers,
        "extra_marks": sum(1 for tok in extra if kind(tok) == "mark"),
        "chars": len(a),
        "chars_matched": sum(size for _, _, size in blocks),
        "numbers_sound": numbers_read == numbers and extra_numbers == 0,
    }