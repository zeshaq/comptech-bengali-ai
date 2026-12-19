"""Can a field format a caller knows catch the silent numeric errors Pages 106 left?

A diagnostic re-analysis of the locked Pages 106 stage. There is no new model read: it reuses
the frozen observations and the locked score, rebuilds the per-token alignment with the
harness's own mapped/match/quality, checks that rebuild against the locked score, and then
measures format rules a caller could apply to the emitted text.

A silent numeric error is a wrong numeric reading written in one digit script with no letter.
No rule on the text alone can tell it from a correct number (results/PAGES106.md). This study
asks whether an expected field format — one digit script, a fixed length, a required letter —
catches those errors, and at what cost in correct numbers referred.

The reconstruction is only trusted after it reproduces the locked token counts exactly; the
analysis then refuses to run otherwise.

Usage, from the repository root with the private stage outside Git:
    python3 eval/silentnum.py analyze --stage <pages106 dir> --run <observation dir> \
        --score <locked pages106 score> [--out <json>]
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import pages104 as base, pages105 as harder
else:
    import pages104 as base
    import pages105 as harder

BN, EN, TO_EN = harder.BN, harder.EN, harder.TO_EN


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_stage(root):
    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    for name, key in (("pages.jsonl", "pages_sha256"), ("references.jsonl", "references_sha256")):
        want, got = meta[key], sha256(root / name)
        if got != want:
            raise SystemExit(f"stage {name} sha256 {got} does not match the lock {want}")
    ledger = [json.loads(line) for line in (root / "pages.jsonl").read_text().splitlines() if line]
    return ledger, meta


def load_run(run):
    rows = [json.loads(line) for line in (Path(run) / "observations.jsonl").read_text().splitlines() if line]
    observed = {row["id"]: row for row in rows}
    if len(observed) != len(rows):
        raise SystemExit("duplicate observation ids")
    return observed


def reconstruct(ledger, observed):
    """Emissions exactly as pages106.score builds them. Passing doc=None is safe: source_box uses
    the document only inside an assertion, and turn_box at rotation 0 is the identity."""
    return [base.mapped(page, None, observed) for page in ledger]


def plain_groups(groups):
    return {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in groups.items()}


def validate(ledger, emissions, score_path):
    """The rebuild must reproduce the locked token counts before any new number is trusted."""
    locked = json.loads(Path(score_path).read_text())["raw"]["tokens"]
    mine = harder.tokens(ledger, emissions)
    if plain_groups(mine["groups"]) != plain_groups(locked["groups"]):
        raise SystemExit("reconstructed token groups do not match the locked score")
    if ({k: dict(v) for k, v in mine["jpeg_against_png"].items()}
            != {k: dict(v) for k, v in locked["jpeg_against_png"].items()}):
        raise SystemExit("reconstructed paired outcomes do not match the locked score")


def scripts(text):
    return {("bn" if c in BN else "en") for c in text if c in BN or c in EN}


def one_script(text):
    return len(scripts(text)) == 1


def has_letter(text):
    return any(c.isascii() and c.isalpha() for c in text)


def role_safe(text):
    try:
        return harder.role(text)
    except Exception:
        return "other"


def per_token(ledger, emissions):
    """One row per labelled reference word: its text, the aligned reading, and the outcome state."""
    rows = []
    for page, lines in zip(ledger, emissions, strict=True):
        gold = base.formats.flatten(page["gold"])
        emitted = base.formats.flatten(lines)
        assigned = {i: j for j, i in base.pages.match(gold, emitted)}
        for i, w in enumerate(gold):
            kind = harder.label(w["text"])
            if kind is None:
                continue
            j = assigned.get(i)
            got = emitted[j]["text"] if j is not None else None
            if j is None:
                state = "unlocated"
            elif got == w["text"]:
                state = "exact"
            elif got.translate(TO_EN) == w["text"].translate(TO_EN):
                state = "script_only"
            else:
                state = "wrong"
            rows.append(dict(arm=page["format"], index=page["index"], layout=page["layout"],
                             ref=w["text"], got=got, kind=kind, state=state, role=role_safe(w["text"])))
    return rows


def is_wrong(row):
    return row["got"] is not None and row["got"] != row["ref"]


def is_silent(row):
    return is_wrong(row) and one_script(row["got"]) and not has_letter(row["got"])


# A format rule is a predicate the caller applies to the emitted reading; True refers the word.
# field_alnum_letter reads the reference label only to mark which fields are alphanumeric, standing
# in for the template knowledge a real caller owns; every other rule sees the reading alone.
RULES = {
    "field_one_script": lambda r: not one_script(r["got"]),
    "field_fixed_length": lambda r: len(r["got"]) != len(r["ref"]),
    "field_mixed": lambda r: one_script(r["got"]),
    "field_alnum_letter": lambda r: r["kind"] in ("one_letter", "letters") and not has_letter(r["got"]),
}


def analyse(rows):
    out = {}
    for arm in ("png", "jpeg"):
        sub = [r for r in rows if r["arm"] == arm]
        silent = [r for r in sub if is_silent(r)]
        correct = [r for r in sub if r["state"] == "exact"]
        wrong = [r for r in sub if is_wrong(r)]
        inventory = Counter((r["kind"], r["state"], r["role"]) for r in silent)
        rules = {name: dict(silent_referred=sum(rule(r) for r in silent),
                            correct_referred=sum(rule(r) for r in correct),
                            wrong_referred=sum(rule(r) for r in wrong))
                 for name, rule in RULES.items()}
        out[arm] = dict(numeric_words=len(sub), silent=len(silent), correct_numeric=len(correct),
                        wrong=len(wrong),
                        silent_inventory={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(inventory.items())},
                        rules=rules)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="action", required=True)
    cmd = subs.add_parser("analyze")
    cmd.add_argument("--stage", type=Path, required=True)
    cmd.add_argument("--run", type=Path, required=True)
    cmd.add_argument("--score", type=Path, required=True)
    cmd.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.action != "analyze":
        raise SystemExit("unknown action")
    ledger, meta = load_stage(args.stage)
    observed = load_run(args.run)
    if len(observed) != meta["unique_inputs"]:
        raise SystemExit(f"run has {len(observed)} observations, stage expects {meta['unique_inputs']}")
    emissions = reconstruct(ledger, observed)
    validate(ledger, emissions, args.score)
    result = analyse(per_token(ledger, emissions))
    result["_meta"] = dict(version=meta["version"], pages_sha256=meta["pages_sha256"],
                           references_sha256=meta["references_sha256"], validated_against_score=True)
    print(json.dumps(result, sort_keys=True, indent=1, ensure_ascii=False))
    if args.out:
        args.out.write_text(json.dumps(result, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()