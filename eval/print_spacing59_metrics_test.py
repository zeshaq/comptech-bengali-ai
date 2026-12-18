"""Synthetic partition, accounting, paired uncertainty and integrity checks."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_spacing59_metrics as m
else:
    import print_spacing59_metrics as m


def word(text, x, u, score=1):
    return dict(text=text, box=[x, 4, u, 18], score=score)


def reference(words, roles, kind="target", view="compact_two"):
    return dict(words=words, roles=roles, kind=kind, view=view, face="Sans", paper="strong",
                blank=not words, script="ascii", code_indices=[i for i, r in enumerate(roles) if r == "code"])


def measure(ref, observed, shapes=None):
    signal = np.zeros((24, 220), dtype=bool)
    for w in shapes or ref["words"]:
        x, y, u, v = w["box"]
        signal[y:v, x:u] = True
    line = m.ink.Line.observe(np.where(signal, 23, 234).astype(np.uint8))
    return m.observe(ref, {s: observed for s in m.SEEDS}, line, signal)


class Decisions(unittest.TestCase):
    def test_repeated_pair_at_noncentral_slot(self):
        same = [word("03", 3, 23), word("03", 30, 50), word("A", 58, 66)]
        ref = reference(same, ["code", "code", "item"])
        clean = measure(ref, same)
        merged = measure(ref, [word("0303", 3, 50), word("A", 58, 66, .75)])
        self.assertEqual(clean.geometry["pair_separate"], 1)
        self.assertEqual(clean.reads[1217]["pair_exact"], 1)
        self.assertEqual(merged.geometry["joined"], 1)
        self.assertEqual(merged.geometry["missed_cuts"], 1)
        self.assertEqual(merged.terms[0]["right_missed"], 1)
        self.assertEqual(merged.terms[1]["left_missed"], 1)
        change = m.compare(clean, merged)
        self.assertEqual(change.geometry["partition_exact_lost"], 1)
        self.assertEqual(change.geometry["separate_to_join"], 1)
        self.assertEqual(change.reads[1217]["exact_pair_to_join"], 1)
        self.assertEqual(change.reads[1217]["correct_lost"], 2)
        self.assertEqual(change.reads[1217]["changed_score"], 1)
        self.assertEqual(change.reads[1217]["changed_text"], 0)

    def test_oversplit_matched_word_is_not_isolated(self):
        whole = [word("A", 2, 10), word("09", 14, 57)]
        ref = reference(whole, ["heading", "code"], view="compact_one")
        broken = [whole[0], word("09", 14, 46), word("", 50, 57)]
        bad = measure(ref, broken, broken)
        self.assertEqual(bad.geometry["single_split"], 1)
        self.assertEqual(bad.geometry["partition_exact"], 0)
        self.assertEqual(bad.terms[1]["false_cuts"], 1)
        self.assertEqual(bad.reads[1217]["all_gold"], 1)
        self.assertEqual(bad.reads[1217]["complete"], 0)
        self.assertEqual(bad.reads[1217]["single_exact"], 0)
        good = measure(ref, whole, broken)
        self.assertEqual(good.geometry["single_isolated"], 1)
        self.assertEqual(m.compare(bad, good).geometry["partition_exact_gained"], 1)

    def test_script_change_preserves_only_digits(self):
        words = [word("০৫.১০", 1, 61)]
        ref = reference(words, ["price"], kind="amount", view="middle")
        original = measure(ref, words)
        translit = measure(ref, [word("05.10", 1, 61)])
        no_dot = measure(ref, [word("০৫১০", 1, 61)])
        self.assertEqual(translit.reads[1218]["script_only"], 1)
        self.assertEqual(no_dot.reads[1218]["script_only"], 0)
        self.assertEqual(no_dot.reads[1218]["digit_exact"], 1)
        self.assertEqual(translit.reads[1218]["digit_value"], 1)
        self.assertEqual(m.compare(original, no_dot).reads[1218]["changed_text"], 1)
        table = m.Tables()
        table.line(ref, translit)
        result = table.result()
        self.assertEqual(result["pooled"]["amount/bengali"]["gold"], 3)
        self.assertEqual(result["pooled"]["amount/bengali"]["correct"], 0)
        self.assertEqual(result["geometry"]["ordinary"]["partition_exact"], 1)
        self.assertNotIn("role/code", result["geometry"])

    def test_blank_needs_zero_regions(self):
        ref = reference([], [], "negative", "negative")
        bar = word("", 8, 38)
        empty, emitted = measure(ref, []), measure(ref, [bar], [bar])
        self.assertEqual(empty.reads[1219]["complete"], 1)
        self.assertEqual(emitted.reads[1219]["blank_correct"], 0)
        self.assertEqual(emitted.reads[1219]["blank_regions"], 1)
        self.assertEqual(emitted.reads[1219]["blank_text"], 0)
        self.assertEqual(m.compare(empty, emitted).geometry["false_foreground_gained"], 1)

    def test_reader_geometry_drift_and_unreachable_box(self):
        a, b = word("A", 1, 11), word("B", 21, 33)
        ref = reference([a, b], ["heading", "item"], "en", "narrow")
        with self.assertRaisesRegex(ValueError, "Unreachable"):
            measure(ref, [a, word("B", 22, 33)])
        with self.assertRaisesRegex(ValueError, "Reader-dependent"):
            m.observe(ref, {1217: [a], 1218: [a, b], 1219: [a]}, None, None)


def fixture():
    """One synthetic group. All arms read the same words, with one deliberate control merger."""
    cfg = dict(group="demo", dimensions=[128, 32], paper="strong", ruled=False,
               order=[*m.panel.k.KINDS, "negative", "target"])
    rows, images, bands = [], {}, {}
    streams = {a: {s: [] for s in m.SEEDS} for a in m.ARMS}
    for kind in cfg["order"]:
        views = (m.panel.k.CODES if kind == "target" else ("negative",) if kind == "negative"
                 else m.panel.k.VIEWS)
        for view in views:
            key = kind+view
            item = dict(id=key, img=key+".png", image_sha256=key, width=128, height=32)
            a, b, c = word("Q", 2, 16), word("08", 22, 46), word("08", 53, 77)
            raw, roles = [a, b], ["item", "number" if kind == "amount" else "heading"]
            if kind == "target":
                raw, roles = ([b, c], ["code", "code"]) if view.endswith("two") else (
                    [word("0808", 22, 77)], ["code"])
            if kind == "negative":
                raw, roles = [], []
            ref = dict(reference(raw, roles, kind, view), group="demo", **item)
            image, _ = m.panel.canvas(cfg, kind)
            for w in raw:
                image.paste(32, w["box"])
            bands[kind, view] = image, ref
            images[key] = np.asarray(image)
            rows.append((len(rows), ref, item))
            for arm in m.ARMS:
                guessed = [word("Q08", 2, 46)] if (kind, view, arm) == ("bn", "compact", "control") else raw
                for seed in m.SEEDS:
                    streams[arm][seed].append(json.dumps(dict(item, words=guessed)).encode())
    pages = [m.panel.page_map(cfg, bands, sp, code) for sp in m.panel.k.VIEWS for code in m.panel.k.CODES]
    return rows, pages, images, streams


class Aggregate(unittest.TestCase):
    def test_crossed_reuse_and_reader_pool(self):
        rows, pages, images, streams = fixture()
        shifts = {a: m.Tables() for a in m.ARMS[:-1]}
        with patch.object(m.ink, "load_image", side_effect=lambda _, item: images[item["id"]]):
            results = m.group_counts(Path("."), rows, pages, streams, shifts)
        old, new = results["control"], results["varied"]
        self.assertEqual((new["geometry"]["unique"]["bands"], new["geometry"]["placed"]["bands"]), (21, 96))
        self.assertEqual(new["geometry"]["ordinary"]["partition_exact"], 16)
        self.assertEqual(old["geometry"]["ordinary"]["partition_exact"], 15)
        self.assertEqual(new["pooled"]["pages"]["exact"], 48)
        self.assertEqual(old["pooled"]["pages"]["ordinary_only"], 12)
        paired = shifts["control"].result()
        self.assertEqual(paired["pooled"]["pages"]["exact_gained"], 12)
        self.assertEqual(paired["geometry"]["ordinary"]["partition_exact_gained"], 1)
        self.assertEqual(paired["pooled"]["placed"]["correct_gained"], 12*2)
        self.assertEqual(new["pooled"]["role/code"]["gold"], 18)
        self.assertNotIn("demo", json.dumps(results))

    def test_page_tamper(self):
        rows, pages, images, _ = fixture()
        refs = {item["id"]: r for _, r, item in rows}
        pixels = {i: v.tobytes() for i, v in images.items()}
        for change in ("pixels", "view", "word"):
            altered = deepcopy(pages)
            if change == "pixels":
                altered[0]["pixel_sha256"] = "f"*64
            elif change == "view":
                altered[0] = altered[-1]
            else:
                altered[0]["lines"][1]["words"][0]["box"][1] += 1
            self.assertRaises(ValueError, list, m.page_ids(altered, refs, pixels))

    def test_paired_bootstrap_one_observation_per_group(self):
        with patch.dict(m.RATES, {"test": ("geometry", "example", "exact", "bands")}, clear=True):
            grouped = {"a": [[0, 1, 2, 2]], "b": [[1, 2, 1, 2]]}
            result = m.intervals(grouped)["control"]["test"]
            self.assertEqual((result["n"], result["baseline"], result["varied"]), (4, 3, 3))
            self.assertEqual((result["delta_pp"], result["interval_pp"]), (0, [-50, 50]))
            self.assertEqual((result["group_up"], result["group_down"]), (1, 1))
            table = {a: {"geometry": {"example": Counter(exact=1, bands=2)}} for a in m.ARMS}
            table["expanded"]["geometry"]["example"]["bands"] = 3
            self.assertRaises(ValueError, m.rate_data, table)

    def test_full_panel_requires_digest_map(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"synthetic"
            path.write_bytes(b"{}\n"*5376)
            h = sha256(path.read_bytes()).hexdigest()
            paths = {a: {s:path for s in m.SEEDS} for a in m.ARMS}
            pins = {a: {s:h for s in m.SEEDS} for a in m.ARMS}
            with patch.object(m,"load",return_value=({},{})), patch.object(m,"intervals",
                    side_effect=RuntimeError("passed file checks")):
                with self.assertRaisesRegex(RuntimeError,"passed file checks"):
                    m.score(tmp,m.PACK,paths,pins=pins)
                with self.assertRaises(ValueError):
                    m.score(tmp,m.PACK,paths,pins=None)

    def test_matching_digest_matrix(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"synthetic"
            path.write_bytes(b"{}\n")
            digest = sha256(path.read_bytes()).hexdigest()
            paths = {a: {s: path for s in m.SEEDS} for a in m.ARMS}
            pins = {a: {s: digest for s in m.SEEDS} for a in m.ARMS}
            self.assertEqual(m.files(paths, pins, 1)[1], pins)
            self.assertRaises(ValueError, m.files, paths, pins, 2)
            pins["expanded"][1217] = "0"*64
            self.assertRaises(ValueError, m.files, paths, pins, 1)
            self.assertRaises(ValueError, m.files, paths, None, 1)


if __name__ == "__main__":
    unittest.main()
