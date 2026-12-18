"""The only page format accepted by either blind reader in study 71."""
from hashlib import sha256
import json
import unicodedata as ud


def unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Repeated property")
    return record


def decode(raw, pin, n):
    if sha256(raw).hexdigest() != pin:
        raise ValueError("Different blind source")
    pages = []
    last = ""
    for line in raw.splitlines():
        page = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
        if type(page) is not dict or set(page) != {"id", "lines"}:
            raise ValueError("Unexpected page metadata")
        lines = page["lines"]
        if type(lines) is not list or len(lines) != 8 or not all(
            type(s) is str and 0 < len(s) <= 128 and s.strip() == s and s.isprintable()
            and ud.normalize("NFC", s) == s for s in lines
        ):
            raise ValueError("Bad line layout")
        text = "\n".join(lines)
        key = sha256(text.encode()).hexdigest()
        if page["id"] != key or key <= last:
            raise ValueError("Changed or reordered source")
        last = key
        pages.append((key, text))
    if len(pages) != n:
        raise ValueError("Incomplete pages")
    return pages
