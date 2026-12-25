"""Reference-free, bounded whole-crop fallback. The CLI replays archived readers."""
import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path

from . import real114_text as rt


@dataclass(frozen=True)
class Decision:
    primary: str
    alternative: str | None
    text: str
    reason: str
    review: bool


def risk(text):
    if "\ufffd" in text:
        return 0
    if any(sum(1 for _ in group) >= 4 and rt.kind(word) == "word"
           for word, group in groupby(text.split())):
        return 1
    return 2 if not text.strip() else None


def numbers(text):
    return [t for t in rt.tokens(text) if rt.kind(t) == "number"]


def plausible(text):
    return risk(text) is None and sum(
        any(c.isalpha() and "\u0980" <= c <= "\u09ff" for c in t)
        for t in rt.tokens(text)) >= 2


def route(primary, read, *, always=False):
    """Plan the entire page before requesting alternatives by crop index."""
    if any(not isinstance(text, str) for text in primary):
        raise ValueError("Missing primary reading")
    priorities = [risk(text) for text in primary]
    ranked = sorted((rank, i) for i, rank in enumerate(priorities) if rank is not None)
    selected = set(range(len(primary))) if always else {i for _, i in ranked[:len(primary)//5]}
    output = []
    for i, text in enumerate(primary):
        alt = read(i) if i in selected else None
        if i in selected and not isinstance(alt, str):
            raise ValueError("Missing alternative")
        flagged = priorities[i] is not None
        reason = "primary"
        if alt is not None and numbers(text) != numbers(alt):
            reason = "numeric disagreement"
        elif flagged and alt is not None and not numbers(text) and plausible(alt):
            reason = "fallback"
        elif flagged:
            reason = "budget" if alt is None else "weak or numeric evidence"
        output.append(Decision(text, alt, alt if reason == "fallback" else text,
                               reason, flagged or reason == "numeric disagreement"))
    return output


def replay(root):
    from .hybrid01 import archive
    totals, pages = archive(root)
    results = {}
    for name in ("primary", "always", "selective"):
        counts = Counter()
        for lines, crops in pages:
            primary = crops["muse"]
            if name == "primary":
                rows = [Decision(t, None, t, "primary", False) for t in primary]
            else:
                rows = route(primary, crops["syllable-27"].__getitem__, always=name == "always")
            counts.update(rt.page(lines, [r.text for r in rows]))
            counts.update(pages=1, crops=len(rows),
                          calls=len(rows) + sum(r.alternative is not None for r in rows),
                          changes=sum(r.text != r.primary for r in rows),
                          conflicts=sum(r.reason == "numeric disagreement" for r in rows),
                          referrals=sum(r.review for r in rows))
        results[name] = dict(counts)
    if any(results["primary"][k] != v for k, v in totals["muse"].items()):
        raise ValueError("Primary control changed")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = replay(args.archive)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True)
