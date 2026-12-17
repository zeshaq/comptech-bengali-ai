"""Score only the frozen printed-words-1 development lines, without a model or training data.

Use STAGE/summary.json and STAGE/dev/ with a separate RUN directory. The
expected model checksum comes from an independent file read. Incomplete
runs yield diagnostic counts with complete=false. Strings are case and
punctuation sensitive. Raw means the decoded Unicode string before NFC.
Line scripts follow the renderer (ASCII digits count as en). Word scripts
follow printed_evidence (ASCII digits alone are neutral). Word slices
overlap. Both single_word and multi_word images are one printed line.
Edit rates and calibration condition on geometric matches. High-score
errors use inclusive .90 and .99 thresholds. Extras stay separate.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import gcer
import printed_evidence as evidence
from printed_evidence import digest, read, require, ratio

FULL = "3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a"


def development(stage):
    evidence.private(stage)
    raw = read(stage / "summary.json")
    require(digest(raw) == FULL, "Expected full printed-words-1 stage")
    split = json.loads(raw)["splits"]["dev"]
    dev, inputs = stage / "dev", stage / "dev/inputs"
    require(not dev.is_symlink() and not inputs.is_symlink(), "Unexpected development link")
    labelled = read(dev / "manifest.jsonl")
    blind = read(inputs / "manifest.jsonl")
    require(digest(labelled) == split["manifest_sha256"] and digest(blind) == split["inputs_sha256"],
            "Changed development manifest")
    refs = [json.loads(row) for row in labelled.splitlines()]
    require(len(refs) == len({r["id"] for r in refs}) == split["images"]
            and sum(len(r["words"]) for r in refs) == split["words"]
            and {p.name for p in inputs.iterdir()} == {"manifest.jsonl", *(r["img"] for r in refs)},
            "Unexpected development inventory")
    for ref, line in zip(refs, blind.splitlines(), strict=True):
        require({k: ref[k] for k in evidence.IDENTITY} == json.loads(line)
                and ref["img"] == ref["id"] + ".png"
                and ref["blank"] is (not ref["words"])
                and ref["label"] == " ".join(w["text"] for w in ref["words"])
                and digest(read(inputs / ref["img"])) == ref["id"] == ref["image_sha256"],
                "Changed development image or identity")
    return refs, split


def originals(raw, refs, aligned):
    """align checks each record and normalizes text. Recover raw strings only for accepted IDs."""
    accepted = {r["id"] for r, (state, _) in zip(refs, aligned, strict=True) if state == "ok"}
    result = {}
    for line in raw.splitlines():
        try:
            row = evidence.parse(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"] in accepted:
            result[row["id"]] = [w["text"] for w in row["words"]]
    return result


def line_groups(targets):
    yield "all"
    if not targets:
        yield "blank"
        return
    yield "positive"
    yield "single_word" if len(targets) == 1 else "multi_word"
    languages = {"bn" if any("\u0980" <= c <= "\u09ff" for c in t) else "en" for t in targets}
    yield "mixed" if len(languages) == 2 else languages.pop()


def word_groups(text, clusters):
    yield "all"
    yield evidence.script(text)
    if any(gcer.conj_class(c) for c in clusters):
        yield "conjunct"
    numbers = evidence.digits(text)
    if numbers:
        yield "digits"
        if any(c.isascii() for c in numbers):
            yield "ascii_digits"
        if any("০" <= c <= "৯" for c in numbers):
            yield "bengali_digits"
        if len(numbers) > 1 and int(numbers[0]) == 0:
            yield "leading_zero"
            if numbers == text:
                yield "pure_leading_zero"
    elif any(c.isalpha() for c in text):
        yield "letters"


def word_counts(target, clusters, raw, matched):
    """Charge misses to recall. Only matched crops have a string and a CTC score."""
    hit = matched is not None and matched["text"] == target
    score = matched["score"] if matched else -1
    c = Counter(gold=1, located=int(matched is not None), localized_exact=int(hit),
                raw_localized_exact=int(raw == target), missed=int(matched is None),
                wrong=int(matched is not None and not hit), cp_ref=0, cp_err=0, g_ref=0, g_err=0,
                matched_ge90=int(score >= .90), wrong_ge90=int(score >= .90 and not hit),
                matched_ge99=int(score >= .99), wrong_ge99=int(score >= .99 and not hit))
    answer = matched["text"] if matched else ""
    c.update(evidence.digit_counts(target, answer))
    if matched:
        c.update(cp_ref=len(target), cp_err=gcer.levenshtein_ops(target, answer)[0],
                 g_ref=len(clusters), g_err=gcer.levenshtein_ops(clusters, gcer.seg(answer))[0])
    return c


def evaluate(refs, raw):
    audit, aligned = evidence.align(refs, raw)
    literals = originals(raw, refs, aligned)
    lines, words, scores = defaultdict(Counter), defaultdict(Counter), []
    for ref, (state, predictions) in zip(refs, aligned, strict=True):
        row = evidence.reading(ref, state, predictions)
        scores.extend(row["confidence"])
        targets = [w["text"] for w in ref["words"]]
        texts = literals.get(ref["id"], [])
        # Reuse exactly the same geometry-only assignment for raw text and scores.
        matches = {i: j for j, i in evidence.match(ref["words"], predictions)}
        c = row["counts"]
        raw_line = bool(targets) and texts == targets
        c.update(raw_line_text=int(raw_line), raw_line_joint=int(raw_line and c["line_ordered"]),
                 raw_localized_exact=sum(targets[i] == texts[j] for i, j in matches.items()),
                 nfc_changed=sum(t != w["text"] for t, w in zip(texts, predictions, strict=True)))
        for threshold in (90, 99):
            hits = [hit for score, hit in row["confidence"] if score >= threshold / 100]
            c[f"extra_ge{threshold}"] = hits.count(None)
            c[f"matched_ge{threshold}"] = len(hits) - hits.count(None)
            c[f"wrong_ge{threshold}"] = hits.count(False)
        for key in line_groups(targets):
            lines[key].update(c)
        for i, target in enumerate(targets):
            j = matches.get(i)
            clusters = gcer.seg(target)
            v = word_counts(target, clusters, texts[j] if j is not None else None,
                            predictions[j] if j is not None else None)
            words["single_word" if len(targets) == 1 else "multi_word"].update(v)
            for key in word_groups(target, clusters):
                words[key].update(v)
    slices = {k: dict(c, joint_recall=ratio(c["localized_exact"], c["gold"]),
                      matched_cer=ratio(c["cp_err"], c["cp_ref"]), matched_ger=ratio(c["g_err"], c["g_ref"]))
              for k, c in words.items()}
    return dict(complete=audit["complete"], audit=audit, words=slices,
                metrics={k: evidence.summary(c) for k, c in lines.items()}, calibration=evidence.calibration(scores))


def score(stage, model_sha, run):
    require(re.fullmatch("[0-9a-f]{64}", model_sha), "Expected independent model SHA-256")
    evidence.private(run)
    refs, split = development(stage)
    raw = read(run / "predictions.jsonl")
    summary = read(run / "summary.json")
    info = evidence.parse(summary)
    expected = dict(model_sha256=model_sha, score_kind="ctc", input_sha256=split["inputs_sha256"],
                    predictions_sha256=digest(raw))
    require(isinstance(info, dict) and isinstance(info.get("tag"), str)
            and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", info["tag"])
            and all(info.get(k) == v for k, v in expected.items()), "Wrong development run or checksum")
    scripts = (__file__, evidence.__file__, gcer.__file__)
    proof = dict(expected, tag=info["tag"], stage_sha256=FULL, manifest_sha256=split["manifest_sha256"],
                 summary_sha256=digest(summary), scripts={Path(p).name: digest(read(Path(p))) for p in scripts})
    return dict(evidence=proof, **evaluate(refs, raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("model_sha", help="independent checkpoint SHA-256")
    parser.add_argument("run", type=Path, help="directory containing summary.json and predictions.jsonl")
    args = parser.parse_args()
    print(json.dumps(score(args.stage, args.model_sha, args.run), indent=2, allow_nan=False))
