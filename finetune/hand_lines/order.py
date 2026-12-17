"""Reversible CTC target permutation for the fixed training-only NFC vocabulary."""
VOCABULARY_SHA256 = "7562f8a47c200c78f2797e7eb0b80dae6f945dd18a6cd2740e609274f3053b37"
BLANK = 0
SYMBOLS = 161
CLASSES = 165
_CONSONANTS = frozenset(range(97, 129)) | {141}
_NUKTA, _VIRAMA = 129, 140
_MOVE = {131: 162, 136: 163, 137: 164}
_LITERAL = {v: k for k, v in _MOVE.items()}


def _validate(ids, last):
    if not isinstance(ids, (list, tuple)) or any(type(t) is not int or not 1 <= t <= last for t in ids):
        raise ValueError("Expected unpadded positive integer IDs in the pinned alphabet")


def _end(ids, start):
    """Maximal C[nukta] (virama C[nukta])* starting here, with controls as boundaries."""
    pos = start
    while pos < len(ids) and ids[pos] in _CONSONANTS:
        pos += 1
        if pos < len(ids) and ids[pos] == _NUKTA:
            pos += 1
        if pos+1 >= len(ids) or ids[pos] != _VIRAMA or ids[pos+1] not in _CONSONANTS:
            break
        pos += 1
    return pos


def _safe_end(ids, pos):
    return pos == len(ids) or ids[pos] not in (_NUKTA, _VIRAMA)


def _split_join(ids, pos):
    """A valid marker cannot split a preceding base plus virama from its following base."""
    if pos < 2 or ids[pos-1] != _VIRAMA:
        return False
    return ids[pos-2] in _CONSONANTS or (
        pos >= 3 and ids[pos-2] == _NUKTA and ids[pos-3] in _CONSONANTS
    )


def encode(ids: list[int]) -> list[int]:
    """Encode logical code point IDs before padding. No repair of unconventional sequences."""
    _validate(ids, SYMBOLS)
    out = []
    i = 0
    while i < len(ids):
        end = _end(ids, i)
        if end == i:
            out.append(ids[i])
            i += 1
            continue
        move = end < len(ids) and ids[end] in _MOVE and _safe_end(ids, end+1)
        if move:
            out.append(_MOVE[ids[end]])
        out.extend(ids[i:end])
        i = end + int(move)
    return out


def logical(ids: list[int]) -> tuple[list[int], int]:
    """Decode the control arm. Every marker is unexpected and stays literal in its observed position."""
    _validate(ids, CLASSES-1)
    return [_LITERAL.get(t, t) for t in ids], sum(t in _LITERAL for t in ids)


def decode(ids: list[int]) -> tuple[list[int], int]:
    """Invert collapsed nonblank IDs. Count invalid markers and emit their literal signs in place."""
    _validate(ids, CLASSES-1)
    out = []
    bad = 0
    i = 0
    while i < len(ids):
        token = ids[i]
        if token not in _LITERAL:
            out.append(token)
            i += 1
            continue
        end = _end(ids, i+1)
        if end == i+1 or not _safe_end(ids, end) or _split_join(ids, i):
            out.append(_LITERAL[token])
            bad += 1
            i += 1
        else:
            out.extend(ids[i+1:end])
            out.append(_LITERAL[token])
            i = end
    return out, bad
