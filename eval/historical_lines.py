"""Workstation-only diagnostic on previously evaluated line crops.

No model calls. Labels and the crop-to-page join stay in memory. Only the
anonymous inputs are staged. See results/HISTORICAL-LINES.md before use.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re

from gcer import conj_class, levenshtein_ops, norm, seg
from hw_score import hn

SEED = 1217
DRAWS = 10_000
CATEGORIES = dict(typed=29, clean=48, hard=29, table=6, other_4=4, other_8=8)
DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def hn_notes(s):
    """Frozen real-line rule from finetune/v2/score_v2.py, which runs on import."""
    s = norm(s or "").translate(DIGITS)
    s = re.sub(r"[\"“”‘’'\x60▪•■]", "", s)
    s = re.sub(r"^[\s\-–—=>⇒)(\[\]]+", "", s)
    s = re.sub(r"^\d+\s*[।.]\s*", "", s)
    s = re.sub(r"[\[\]()]", "", s)
    s = re.sub(r"\s*[-–—]\s*", " - ", s).strip(" -")
    return norm(re.sub(r"\s+([,.;:?!।])", r"\1", s))


VIEWS = {"script": hn, "legacy": hn_notes}


def _require(condition):
    if not condition:
        raise ValueError("historical fixture or prediction contract mismatch")


def _categories(records):
    """Only return public aggregate descriptions, never raw category values."""
    aliases = {}
    for key, count in Counter(r["cat"] for r in records).items():
        lower = key.casefold()
        if "typ" in lower or "print" in lower:
            tag = "typed"
        elif "clean" in lower:
            tag = "clean"
        elif "hard" in lower:
            tag = "hard"
        elif "table" in lower:
            tag = "table"
        else:
            tag = f"other_{count}"
        _require(CATEGORIES.get(tag) == count)
        aliases[key] = tag
    _require(len(aliases) == len(CATEGORIES) and set(aliases.values()) == set(CATEGORIES))
    return aliases


def _image(path):
    from PIL import Image

    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        _require(im.format == "JPEG" and im.mode == "RGB")
        # The reviewed files contain a basic JFIF header only. Never stage a new
        # EXIF, XMP, comment or embedded thumbnail along with the pixels.
        _require(len(im.applist) == 1 and im.applist[0][0] == "APP0")
        header = im.applist[0][1]
        _require(len(header) == 14 and header.startswith(b"JFIF\0") and header.endswith(b"\0\0"))
        _require(set(im.info) <= {"jfif", "jfif_version", "jfif_unit", "jfif_density"})
        _require(raw.endswith(b"\xff\xd9"))
        pixels = (im.size, sha256(im.tobytes()).digest())
    return sha256(raw).hexdigest(), pixels


def _read(root):
    pages, images = {}, defaultdict(list)
    ids, records = set(), []
    for part, n, n_pages, high in (("notes", 46, 9, 36), ("r2", 124, 14, 98)):
        base = Path(root) / (part + "_lines")
        manifest = base / "manifest.jsonl"
        _require(not any(p.is_symlink() for p in (base, manifest, base / "lines")))
        rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
        _require(len(rows) == n and len({r["page"] for r in rows}) == n_pages)
        _require(sum(r["gt_conf"] == "high" for r in rows) == high)
        categories = _categories(rows) if part == "r2" else {}
        paths = set()
        for r in rows:
            name = r["id"]
            _require(name and name not in ids and Path(name).name == name)
            ids.add(name)
            _require(r["kind"] == "line" and r["img"] == f"lines/{name}.jpg")
            path = base / r["img"]
            _require(path.is_file() and not path.is_symlink())
            paths.add(path)
            digest, pixels = _image(path)
            page = pages.setdefault(r["page"], len(pages))
            _require(r["page"] and r["gt_conf"] in {"high", "medium", "med"})
            _require(all(f(r["ref"]) for f in VIEWS.values()))
            # A distinct key per observation, including identical pixels on the same page.
            key = sha256(f"historical-1/{len(records)}/{digest}".encode()).hexdigest()
            item = dict(id=key, img=key + ".jpg", image_sha256=digest)
            label = dict(id=key, image_sha256=digest, ref=r["ref"], page=page, round=part,
                         category=categories[r["cat"]] if part == "r2" else None,
                         confidence="high" if r["gt_conf"] == "high" else "medium", conflict=False)
            images[pixels].append(label)
            records.append((label, item, path))
        _require(paths == set((base / "lines").glob("*.jpg")))
    _require(len(pages) == 23 and len(images) == 167)
    for group in images.values():
        if len(group) == 1:
            continue
        _require(len(group) == 2 and all(r["round"] == "notes" for r in group))
        a, b = group
        _require(a["image_sha256"] == b["image_sha256"] and a["page"] == b["page"])
        _require(all(f(a["ref"]) != f(b["ref"]) for f in VIEWS.values()))
        a["conflict"] = b["conflict"] = True
    _require(len({item["id"] for _, item, _ in records}) == 170)
    random.Random(SEED).shuffle(records)
    return records


def _records(root):
    # Paths, decoder exceptions and malformed source content must not enter logs.
    try:
        return _read(root)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise ValueError("invalid private historical fixtures") from None


def prepare(root):
    """Return paired, shuffled lists of private labels and blind benchmark inputs."""
    records = _records(root)
    return [r for r, _, _ in records], [item for _, item, _ in records]


def _write(path, data):
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(data)
    except OSError:
        raise OSError("cannot stage a private input") from None


def stage(root, destination):
    """Stage immutable JPEG bytes and the blind manifest only, outside any worktree."""
    if Path(destination).exists() or Path(destination).is_symlink():
        raise FileExistsError("a new staging directory is required")
    out = Path(destination).resolve()
    if any((d / ".git").exists() for d in (out, *out.parents)) or out.is_relative_to(Path(root).resolve()):
        raise ValueError("choose new private storage outside the sources and Git")
    records = _records(root)
    out.mkdir(mode=0o700)
    for _, item, path in records:
        try:
            raw = path.read_bytes()
        except OSError:
            raise ValueError("historical source unavailable") from None
        _require(sha256(raw).hexdigest() == item["image_sha256"])
        _write(out / item["img"], raw)
    inputs = [item for _, item, _ in records]
    _write(out / "manifest.jsonl", b"".join(json.dumps(r).encode() + b"\n" for r in inputs))
    return [r for r, _, _ in records], inputs


def _groups(private):
    groups = defaultdict(list)
    for i, label in enumerate(private):
        part = label["round"]
        confidence = label["confidence"]
        _require(part in {"notes", "r2"} and confidence in {"high", "medium"})
        tags = ["all", part, confidence, part + "_" + confidence]
        if part == "r2":
            _require(label["category"] in CATEGORIES)
            tags.append("r2_" + label["category"])
        if label["conflict"]:
            tags.append("conflicts")
        else:
            tags.extend(("conflict_free", part + "_conflict_free"))
            if confidence == "high":
                tags.append("conflict_free_high")
        for tag in tags:
            groups[tag].append(i)
    return groups


def _validate(private, predictions):
    seen = set()
    for label, row in zip(private, predictions, strict=True):
        key = label["id"]
        _require(re.fullmatch("[a-f0-9]{64}", key) and key not in seen and row.get("id") == key)
        seen.add(key)
        _require(row.get("img", key + ".jpg") == key + ".jpg")
        _require(row.get("image_sha256", label["image_sha256"]) == label["image_sha256"])
        _require(isinstance(row.get("hyp"), str) and type(row.get("truncated")) is bool)
    _require(seen)


def _digits(s):
    return "".join(c for c in s if c.isdecimal())


def _measure(label, row, normalize):
    a, b = normalize(label["ref"]), normalize(row["hyp"])
    _require(a)
    ac, bc = Counter(a.replace(" ", "")), Counter(b.replace(" ", ""))
    overlap = (ac & bc).total() / max(1, ac.total(), bc.total())
    clusters = seg(a)
    errors, alignment = levenshtein_ops(clusters, seg(b))
    conjuncts = [ok for c, ok in zip(clusters, alignment, strict=True) if conj_class(c)]
    x, y = _digits(a), _digits(b)
    changed = bool(x) and x != y
    value = changed and list(map(int, x)) != list(map(int, y))
    return dict(lines=1, exact=int(a == b), raw_empty=int(not row["hyp"].strip()),
                empty=int(not b), low_overlap=int(bool(b) and overlap < .30),
                caps=int(row["truncated"]), cp_ref=len(a), cp_err=levenshtein_ops(a, b)[0],
                g_ref=len(clusters), g_err=errors, conj_ref=len(conjuncts), conj_ok=sum(conjuncts),
                digit_lines=int(bool(x)), digit_count=len(x), digit_changes=int(changed),
                digit_value_changes=int(value), script_only=int(changed and not value),
                invented_digits=int(not x and bool(y)))


def _pct(n, d):
    return round(100 * n / d, 4) if d else None


def score(private, predictions):
    """Return aggregate-only counts and percentages for both normalization rules."""
    _validate(private, predictions)
    groups = _groups(private)
    result = {}
    for view, normalize in VIEWS.items():
        rows = [_measure(a, b, normalize) for a, b in zip(private, predictions, strict=True)]
        result[view] = {}
        for name, indices in groups.items():
            c = Counter()
            for i in indices:
                c.update(rows[i])
            result[view][name] = dict(c, pages=len({private[i]["page"] for i in indices}),
                                      ger=_pct(c["g_err"], c["g_ref"]), cer=_pct(c["cp_err"], c["cp_ref"]),
                                      conjunct_recall=_pct(c["conj_ok"], c["conj_ref"]))
            if name == "conflicts":
                readings = defaultdict(set)
                for i in indices:
                    readings[private[i]["image_sha256"]].add(normalize(predictions[i]["hyp"]))
                result[view][name]["disagreeing_pairs"] = sum(len(v) > 1 for v in readings.values())
    return result


def _interval(by_page):
    rng = random.Random(SEED)
    pool = [by_page[p] for p in sorted(by_page)]
    deltas = []
    for _ in range(DRAWS):
        sample = rng.choices(pool, k=len(pool))
        deltas.append(100 * sum(x for x, _ in sample) / sum(n for _, n in sample))
    deltas.sort()
    k = DRAWS // 40
    return [round(deltas[k], 4), round(deltas[-1-k], 4)]


def paired(private, control, treatment):
    """Treatment minus control. Jointly resample whole pages for round two only."""
    _validate(private, control)
    _validate(private, treatment)
    groups = _groups(private)
    result = {}
    for view, normalize in VIEWS.items():
        diffs = []
        for label, before, after in zip(private, control, treatment, strict=True):
            a, b = _measure(label, before, normalize), _measure(label, after, normalize)
            diff = dict(lines=1, g_ref=a["g_ref"], g_err_delta=b["g_err"] - a["g_err"],
                        exact_gained=int(b["exact"] > a["exact"]), exact_lost=int(b["exact"] < a["exact"]))
            for key in ("empty", "low_overlap", "caps", "digit_changes", "digit_value_changes",
                        "script_only", "invented_digits"):
                diff[key + "_introduced"] = int(b[key] > a[key])
                diff[key + "_resolved"] = int(b[key] < a[key])
            diffs.append(diff)
        result[view] = {}
        for name, indices in groups.items():
            c, pages = Counter(), defaultdict(lambda: [0, 0])
            for i in indices:
                c.update(diffs[i])
                page = pages[private[i]["page"]]
                page[0] += diffs[i]["g_err_delta"]
                page[1] += diffs[i]["g_ref"]
            result[view][name] = dict(c, pages=len(pages),
                                      ger_delta_pp=_pct(c["g_err_delta"], c["g_ref"]))
            if name == "r2":
                result[view][name]["ger_delta_pp_95"] = _interval(pages)
    return result
