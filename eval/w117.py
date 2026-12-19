"""The Pages 110 wide blur rule on Real 114's real-scan pages — CPU only, no model runs.

The measure and the threshold are Pages 110's, unchanged: a page's steepness is the median of its
segmenter line crops' steepness and the ``wide`` rule refers it when that median is below 565. The
crops, the page ledger and the frozen reader's reading are Real 114's locked test stage and its
stored syllable-27 observations; nothing is re-read, re-segmented or refitted. The numeric-error
labels are the Real 114 text scorer's per-page soundness. See results/W117-PROTOCOL.md.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import statistics

import pages104 as base
import pages110
import real114_text as rt

digest, require = base.digest, base.require
confidence = base.confidence

# The measure and the scorer are the exact Pages 110 and Real 114 code, pinned so the formula and
# the labels cannot drift from the studies that fixed them.
PINS = {"pages110.py": "bcdb886cdedf99738e2744279d910c367ce5cc0075b3859db65795f1f6ac33a2",
        "pages109.py": "ebacb8560540227e979c80a07529d8f2d6ad765f1deb2ff940be8fab0f170752",
        "pages104.py": "71145385038e810e803278b0ad850011b5e2934314e3fc01614ffba0d9f7d86f",
        "real114_text.py": "31bc7da34ea6260cfb83e0f5bc78f3ea61a0a12498809672c87ba4ca601929b7"}
# Real 114's locked test stage (results/REAL114.md), reused here without re-staging.
REAL114_TEST_LOCK = "a461ee0471cea64aeaec25d6a92169c4668505a6fec81dfd39a5ad37fe8f156f"
WIDE = pages110.THRESHOLDS["wide"]
# Pages 110's own `wide` false-referral rate on its full panel: 146 of 424 error-free pages referred.
WIDE_FALSE_BOUND = (146, 424)
MEASURE_VERSION = "w117-measure-1"


def _pins():
    here = Path(__file__).resolve().parent
    require(all(digest((here / name).read_bytes()) == pin for name, pin in PINS.items()),
            "The Pages 110 measure or the Real 114 scorer changed")


def _stage(staged):
    """Real 114's locked test stage, verified against its lock; the lock and the page ledger."""
    staged = Path(staged)
    lock_bytes = (staged / "lock.json").read_bytes()
    require(digest(lock_bytes) == REAL114_TEST_LOCK, "the staged set is not Real 114's locked test stage")
    lock = json.loads(lock_bytes)
    require(lock.get("version") == "real114-lock-1" and lock.get("split") == "test", "wrong Real 114 stage")
    ledger = [json.loads(line) for line in (staged / "ledger.jsonl").read_text().splitlines() if line.strip()]
    return lock, ledger


def _page_steepness(staged, bands):
    """The median steepness of a page's segmenter line crops; None when it has no kept crop."""
    values = [pages110.steepness((Path(staged) / "inputs" / (band["id"] + ".png")).read_bytes())
              for band in bands]
    return statistics.median(values) if values else None


def measure(staged, out):
    """Every page's steepness and referral under the unchanged threshold, locked before any label."""
    _pins()
    lock, ledger = _stage(staged)
    pages = {}
    for page in ledger:
        if page["aside"]:
            continue
        steep = _page_steepness(staged, page["bands"])
        pages[page["id"]] = {"steepness": steep, "referred": steep is not None and steep < WIDE}
    body = dict(version=MEASURE_VERSION, manifest_sha256=lock["manifest_sha256"],
                ledger_sha256=lock["ledger_sha256"], wide=WIDE, pages=pages)
    raw = (json.dumps(body, sort_keys=True, allow_nan=False) + "\n").encode()
    with open(out, "xb") as stream:
        stream.write(raw)
    return digest(raw), len(pages)


def _ranking(facts):
    """The probability that a page with a numeric error has a lower steepness than one without."""
    bad = [f["steepness"] for f in facts if f["error"] and f["steepness"] is not None]
    good = [f["steepness"] for f in facts if not f["error"] and f["steepness"] is not None]
    wins = sum((b < g) + (b == g) / 2 for b in bad for g in good)
    return dict(pages=len(bad) + len(good), with_error=len(bad), without_error=len(good),
                error_page_scores_lower=wins / (len(bad) * len(good)) if bad and good else None)


def _spread(facts):
    values = sorted(f["steepness"] for f in facts if f["steepness"] is not None)
    return dict(low=values[0], median=statistics.median(values), high=values[-1]) if values else None


def _complete(counts):
    """A page was read exactly: every word, number and mark matched and nothing was added."""
    return (counts["words_read"] == counts["words"] and counts["numbers_read"] == counts["numbers"]
            and counts["marks_read"] == counts["marks"] and counts["extra_words"] == 0
            and counts["extra_numbers"] == 0 and counts["extra_marks"] == 0)


def _tally(facts):
    """The four page outcomes, the complete count and the two lines from the per-page facts."""
    outcomes = Counter()
    for fact in facts:
        outcomes[("referred" if fact["referred"] else "automatic") + ("_error" if fact["error"] else "_clean")] += 1
    outcomes["referred_complete"] = sum(1 for f in facts if f["referred"] and not f["error"] and f["complete"])
    referred_error, automatic_error = outcomes["referred_error"], outcomes["automatic_error"]
    referred_clean, automatic_clean = outcomes["referred_clean"], outcomes["automatic_clean"]
    total_error, total_clean = referred_error + automatic_error, referred_clean + automatic_clean
    coverage = referred_error / total_error if total_error else None
    false_rate = referred_clean / total_clean if total_clean else None
    bound = WIDE_FALSE_BOUND[0] / WIDE_FALSE_BOUND[1]
    lines = dict(
        coverage=dict(referred=referred_error, total=total_error, rate=coverage,
                      met=coverage is not None and coverage >= 0.9),
        false_referral=dict(referred=referred_clean, total=total_clean, rate=false_rate,
                            bound="%d/%d" % WIDE_FALSE_BOUND, met=false_rate is not None and false_rate <= bound),
    )
    lines["met"] = lines["coverage"]["met"] and lines["false_referral"]["met"]
    return outcomes, lines


def _aside_counts(ledger):
    """How many pages each set-aside rule removed, with the total kept, counted as Real 114 counts them."""
    out = Counter(page["aside_reason"] for page in ledger if page["aside"])
    out["kept"] = sum(not page["aside"] for page in ledger)
    return dict(out)


def score(staged, index_json, runs, measure_path, out):
    """The locked referral against the frozen reader's numeric errors: outcomes, lines and counts."""
    _pins()
    lock, ledger = _stage(staged)
    measure_raw = Path(measure_path).read_bytes()
    measure = json.loads(measure_raw)
    require(measure["version"] == MEASURE_VERSION and measure["wide"] == WIDE
            and measure["manifest_sha256"] == lock["manifest_sha256"]
            and measure["ledger_sha256"] == lock["ledger_sha256"], "the measure does not match this stage")
    transcripts = {row["id"]: row["lines"] for row in json.loads(Path(index_json).read_text())}
    _, records = confidence.load_run(Path(runs) / "syllable-27", Path(staged) / "inputs",
                                     lock["manifest_sha256"])
    readings = {rec["id"]: " ".join(word["text"] for word in rec["words"]) for rec in records}
    facts, per_book = [], defaultdict(Counter)
    for page in ledger:
        if page["aside"]:
            continue
        counts = rt.page(transcripts[page["id"]], [readings[band["id"]] for band in page["bands"]])
        referred = measure["pages"][page["id"]]["referred"]
        fact = dict(book=page["book"], error=not counts["numbers_sound"], complete=_complete(counts),
                    referred=referred, steepness=measure["pages"][page["id"]]["steepness"])
        facts.append(fact)
        table = per_book[page["book"]]
        table["pages"] += 1
        table["with_error"] += int(fact["error"])
        table["referred"] += int(referred)
        table["referred_error"] += int(referred and fact["error"])
        table["referred_clean"] += int(referred and not fact["error"])
        table["automatic_error"] += int(not referred and fact["error"])
        table["automatic_clean"] += int(not referred and not fact["error"])
        table["referred_complete"] += int(referred and not fact["error"] and fact["complete"])
    outcomes, lines = _tally(facts)
    result = dict(
        study=dict(measure_sha256=digest(measure_raw), manifest_sha256=lock["manifest_sha256"],
                   ledger_sha256=lock["ledger_sha256"], harness_sha256=digest(Path(__file__).read_bytes()),
                   wide=WIDE),
        pages_scored=len(facts), aside=_aside_counts(ledger), outcomes=dict(outcomes), lines=lines,
        steepness=dict(all=_spread(facts), with_error=_spread([f for f in facts if f["error"]]),
                       without_error=_spread([f for f in facts if not f["error"]])),
        ranking=_ranking(facts),
        by_book={book: dict(table) for book, table in sorted(per_book.items())},
    )
    text = json.dumps(result, sort_keys=True, allow_nan=False) + "\n"
    with open(out, "x") as stream:
        stream.write(text)
    return digest(text.encode())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("measure", help="compute and lock every page's steepness and referral")
    p.add_argument("staged", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score", help="read the referral against the numeric errors and report the lines")
    p.add_argument("staged", type=Path)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--measure", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "measure":
        lock_sha, pages = measure(args.staged, args.out)
        print(lock_sha, pages, "pages measured")
    else:
        print(score(args.staged, args.index, args.runs, args.measure, args.out))


if __name__ == "__main__":
    main()