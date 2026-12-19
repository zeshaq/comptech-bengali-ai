"""PaddleOCR v1 line text on the locked Blur 111 crops, beside the frozen scratch reader, scored as text only.

v1 returns a line of text and no word positions, so both readers are scored on text alone here.
See results/V1LINES112-PROTOCOL.md.
"""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import unicodedata

if __package__:
    from . import blur111 as panel, pages104 as base
else:
    import blur111 as panel
    import pages104 as base

formats, content, confidence = base.formats, base.content, base.confidence
checked, digest, require = base.checked, base.digest, base.require
ARMS, SHARP, KNEE, PAGES = panel.ARMS, panel.SHARP, panel.KNEE, panel.PAGES
V1 = dict(repo="zeshaq/comptech-paddleocr-bangla", revision="89dff80b34cb7c70e914d75deb67d3ab414a3c02",
          script_sha256="dfcac7c6bb47abeec62950342f6f6ca86483deeef7ac7453109514df90f1e5e7", prompt="OCR:",
          decode=dict(do_sample=False, max_new_tokens=256, use_cache=True), batch_size=1, seed=42)
READERS = ("v1", "scratch")
WORDS_PERCENT, NUMERIC_PERCENT = 98, 99
PINS = {"blur111.py": "4e97a68c1e8cdceb5411fb76e0952a73436c5a8d7eb9de842b2ae86b373ad69c"}


def tokens(text):
    """A reading as words: Unicode NFC, split on any white space."""
    return unicodedata.normalize("NFC", text).split()


def matched(reference, reading):
    """For each reference word, whether the reading has the same word in the same order; and the unmatched reading."""
    blocks = SequenceMatcher(None, reference, reading, autojunk=False).get_matching_blocks()
    kept, used = [False] * len(reference), [False] * len(reading)
    for a, b, size in blocks:
        for k in range(size):
            kept[a + k] = used[b + k] = True
    return kept, [word for word, hit in zip(reading, used) if not hit]


def lines(ledger):
    """Every prepared crop with the reference words of the one line it holds."""
    for page in ledger:
        require(not page["error"] and len(page["bands"]) == len(page["gold"]), "a page without one crop per line")
        for band, row in zip(page["bands"], page["gold"], strict=True):
            require(band["source"][1] <= row["box"][1] and row["box"][3] <= band["source"][3], "a crop that misses its line")
            yield page, band["id"], [unicodedata.normalize("NFC", w["text"]) for w in row["words"]]


def tally(ledger, texts):
    """Text-only counts for each arm and arm group, and each page's and line's outcome for pairing."""
    groups, outcomes, pages = defaultdict(Counter), {}, defaultdict(lambda: dict(exact=True, sound=True))
    for page, key, reference in lines(ledger):
        reading = tokens(texts[key])
        kept, spare = matched(reference, reading)
        numeric = [hit for word, hit in zip(reference, kept) if base.numeric(word)]
        exact = reading == reference
        state = pages[page["format"], page["index"]]
        state["exact"] &= exact
        state["sound"] &= all(numeric) and not any(base.numeric(word) for word in spare)
        outcomes.setdefault((page["format"], page["index"]), dict(line=[], number=[]))
        outcomes[page["format"], page["index"]]["line"].append(exact)
        outcomes[page["format"], page["index"]]["number"] += numeric
        for scope in scopes(page["format"]):
            groups[scope].update(lines=1, lines_exact=int(exact), words=len(reference), words_exact=sum(kept),
                                 numeric_words=len(numeric), numeric_exact=sum(numeric), extra_words=len(spare),
                                 empty_lines=int(not reading))
    for (arm, index), state in pages.items():
        outcomes[arm, index].update(page=[state["exact"]], sound=[state["sound"]])
        for scope in scopes(arm):
            groups[scope].update(pages=1, pages_exact=int(state["exact"]), numeric_error_pages=int(not state["sound"]))
    return groups, outcomes


def scopes(arm):
    return [arm] + [group for group, arms in (("sharp", SHARP), ("knee", KNEE)) if arm in arms]


def paired(first, second):
    """What both readers got, what the second lost and what it gained, by arm and arm group."""
    out = defaultdict(Counter)
    for (arm, index), before in first.items():
        after = second[arm, index]
        for key, values in before.items():
            both = list(zip(values, after[key], strict=True))
            for scope in scopes(arm):
                out[scope].update({key + "_both": sum(x and y for x, y in both),
                                   key + "_lost": sum(x and not y for x, y in both),
                                   key + "_gained": sum(not x and y for x, y in both),
                                   key + "_neither": sum(not x and not y for x, y in both)})
    return out


def verdict(v1, scratch):
    """The two lines fixed in the protocol."""
    sharp, knee = v1["sharp"], (scratch["knee"]["numeric_error_pages"], v1["knee"]["numeric_error_pages"])
    return dict(
        sharp=dict(words_exact=sharp["words_exact"], words=sharp["words"], numeric_exact=sharp["numeric_exact"],
                   numeric_words=sharp["numeric_words"],
                   met=100 * sharp["words_exact"] >= WORDS_PERCENT * sharp["words"]
                   and 100 * sharp["numeric_exact"] >= NUMERIC_PERCENT * sharp["numeric_words"]),
        knee=dict(scratch=knee[0], v1=knee[1], met=2 * knee[1] <= knee[0]))


def load_v1(run, inputs, expected):
    """The benchmark's own summary and one text for every blind crop, in manifest order."""
    blind = checked(inputs / "manifest.jsonl", expected)
    rows = [json.loads(line) for line in blind.splitlines()]
    summary = json.loads(content.read(run / "summary.json"))
    require(all(summary.get(k) == v for k, v in V1.items())
            and summary["input_sha256"] == hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            and summary["n"] == len(rows) and summary["gpu"] == "NVIDIA L40S" and summary["torch"] == "2.8.0+cu128",
            "unexpected benchmark run")
    raw = content.read(run / "predictions.jsonl")
    predictions = [json.loads(line) for line in raw.splitlines()]
    require(len(predictions) == len(rows), "missing or extra readings")
    texts = {}
    for row, out in zip(rows, predictions, strict=True):
        require(all(out.get(k) == v for k, v in row.items()) and out["engine"] == V1["repo"]
                and out["revision"] == V1["revision"] and type(out["hyp"]) is str
                and out["hyp"] == out["raw_hyp"].strip(), "reading out of order or unbound")
        texts[row["id"]] = out["hyp"]
    proof = dict(summary=digest(content.read(run / "summary.json")), predictions=digest(raw), count=len(rows),
                 empty=summary["empty"], truncated=summary["truncated"], seconds=summary["seconds"],
                 peak_reserved_mib=summary["peak_reserved_mib"],
                 gpu=digest(summary["gpu_uuid"].encode()))
    require(proof["empty"] == sum(not t for t in texts.values())
            and proof["truncated"] == sum(out["truncated"] for out in predictions), "summary disagrees with readings")
    return proof, texts


def joined(rows):
    """Each observed crop's words in reading order as one line of text. Positions and scores are left out."""
    return {row["id"]: " ".join(w["text"] for w in row["words"]) for row in rows}


def load_scratch(run, inputs, expected):
    """The frozen reader's words on the same crops, joined into one line of text each."""
    proof, rows = confidence.load_run(run, inputs, expected)
    return proof, joined(rows)


def score(engine, root, lock_sha, v1_run, scratch_run):
    for file, pin in PINS.items():
        checked(Path(__file__).with_name(file), pin)
    ledger, _, _, meta = panel.verify(engine, root, lock_sha)
    inputs = root / "inputs"
    result, outcomes = dict(study=dict(panel=meta["lock_sha256"], inputs=meta["inputs_sha256"], arms=list(ARMS),
                                       harness_sha256=digest(content.read(Path(__file__))), v1=V1), readers={}), {}
    for reader, (proof, texts) in (("v1", load_v1(v1_run, inputs, meta["inputs_sha256"])),
                                   ("scratch", load_scratch(scratch_run, inputs, meta["inputs_sha256"]))):
        require(proof["count"] == meta["unique_inputs"] == len(texts), "wrong crop population")
        groups, outcomes[reader] = tally(ledger, texts)
        result["readers"][reader] = dict(run=proof, groups=groups)
    result["v1_against_scratch"] = paired(outcomes["scratch"], outcomes["v1"])
    result["verdict"] = verdict(result["readers"]["v1"]["groups"], result["readers"]["scratch"]["groups"])
    return result


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reader", type=Path, default=Path.home() / "comptech-document-reader")
    parser.add_argument("--lock-sha", required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    with formats.pinned(args.reader) as engine:
        print(json.dumps(score(engine, args.root, args.lock_sha, args.v1, args.scratch), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
