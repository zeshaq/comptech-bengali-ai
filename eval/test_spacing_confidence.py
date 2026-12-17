"""Small synthetic records only. Never use a real observer or held-out data."""
from copy import deepcopy
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import spacing_confidence as sc


def example(gold=("ক",), output=("ক",), *, index="unit", spacing="regular", p=.98):
    key = sc.digest(str(index).encode())
    item = dict(id=key, img=key+".png", image_sha256=key, width=100, height=60)

    def boxes(tokens):
        return [dict(text=t, box=[4+16*i, 3, 16+16*i, 15]) for i, t in enumerate(tokens)]

    ref = dict(item, words=boxes(gold), group=key, blank=not gold, spacing=spacing if gold else "none")
    words = [dict(w, score=p) for w in boxes(output)]
    gaps = []
    for i in range(len(words)):
        if i:
            gaps.append([16*i, 16*i+4, 0.])
        gaps.append([7+16*i, 9+16*i, -1.])
    row = dict(item, words=words, extent=sc.lc.rectangle([w["box"] for w in words]), gaps=gaps, contrast=112)
    return ref, row


def selection(records):
    refs = [r for (r, _), _ in records]
    rows = [r for (_, r), _ in records]
    predictions = [([p]*len(row["words"]), p if row["words"] else None) for (_, row), p in records]
    return sc.evaluate(refs, rows, predictions, intervals=False)["scopes"]


class Confidence(unittest.TestCase):
    def test_features_do_not_depend_on_selected_head_magnitudes(self):
        tokens = ("ড", "07", "ABC")
        _, row = example(tokens, tokens)
        row["gaps"][2][1] += 1
        word, line = sc.features(row)
        self.assertEqual(line["min_cut_width"], 4/12)
        self.assertEqual(line["max_rejected_width"], 3/12)
        self.assertEqual([w["max_internal_width"] for w in word], [2/12, 3/12, 2/12])
        self.assertTrue(all(w["min_adjacent_width"] == 4/12 for w in word))
        self.assertFalse({"neighboring", "internal"} & word[0].keys())
        self.assertFalse({"weakest_inside", "worst_cut"} & line.keys())
        other = deepcopy(row)
        for g in other["gaps"]:
            g[2] = 173. if g[2] >= 0 else -1e-12
        self.assertEqual(sc.features(row), sc.features(other))
        self.assertEqual(sc.features(example(output=())[1]), ([], None))
        self.assertEqual(sc.features(example()[1])[0][0]["min_adjacent_width"], 0.)
        with self.assertRaises(ValueError):
            sc.features(dict(row, spacing="narrow"))
        for invalid in (math.nan, math.inf, True, 1):
            with self.assertRaises(ValueError):
                other["gaps"][0][2] = invalid
                sc.features(other)

    def test_line_word_rejection_miss_blank_and_digit_risks(self):
        results = selection([
            (example(("১২",), ("১২",)), .90),
            (example(("০১",), ("01",)), .99),
            (example(("০২",), ("২",)), .90),
            (example((), ("2",)), 1.),
            (example(("১১",), ()), None),
            (example((), ()), None),
            (example(), .2),
            (example(("এ", "০১"), ("এ",), spacing="narrow"), .995),
        ])
        all_views = results["all"]
        self.assertEqual(all_views["counts"]["gold"], 7)
        self.assertEqual(all_views["counts"]["emitted"], 6)
        self.assertEqual(all_views["counts"]["missed"], 2)
        self.assertEqual(all_views["counts"]["extra"], 1)
        a = all_views["selective"]["0.9"]
        accepted = a["line"]["retained"]
        self.assertEqual(accepted["errors"], 4)
        self.assertEqual(accepted["blank_emitted"], 1)
        self.assertEqual(accepted["missed_digit"], 1)
        self.assertEqual(accepted["value_errors"], 2)
        self.assertEqual(accepted["digit_script_only"], 1)
        self.assertEqual(accepted["dropped_zero"], 1)
        self.assertEqual(accepted["unexpected_digit_words"], 1)
        self.assertEqual(accepted["risk"], .8)
        self.assertEqual(a["line"]["rejected"]["exact"], 1)
        self.assertEqual(a["line"]["absent"]["no_line"], 1)
        self.assertEqual(a["line"]["absent"]["blank_correct"], 1)
        self.assertEqual(a["word"]["retained"]["errors"], 3)
        self.assertEqual(a["word"]["absent"]["missed"], 2)
        self.assertEqual(a["word"]["rejected"]["correct"], 1)
        self.assertEqual(all_views["selective"]["0.99"]["word"]["retained"]["emitted"], 3)
        self.assertIsNone(results["blank"]["selective"]["0.9"]["line"]["absent"]["risk"])
        self.assertEqual(results["narrow"]["counts"]["gold"], 2)
        self.assertEqual(results["regular"]["counts"], results["single"]["counts"])

    def test_line_extent_and_paired_spacing_scopes(self):
        ref, row = example(("A", "B"), ("A", "B"))
        ref["words"][0]["box"] = [20, 20, 40, 40]
        ref["words"][1]["box"] = [45, 20, 65, 40]
        row["words"][0]["box"] = [20, 0, 40, 40]
        row["words"][1]["box"] = [45, 20, 65, 60]
        row.update(extent=[20, 0, 65, 60], gaps=[[40, 45, 0]])
        sc.features(row)
        d = selection([((ref, row), 1.)])["multi/regular"]["counts"]
        self.assertEqual((d["correct"], d["exact"], d["extent_loss"]), (2, 0, 1))
        for name in ("regular", "narrow", "middle", "uneven"):
            result = selection([(example(("a", "b", "c"), ("a", "b", "c"), spacing=name), .3)])
            self.assertEqual(result[name]["counts"]["gold"], 3)
            if name != "uneven":
                self.assertEqual(result["long/"+name], result[name])


def write(path, data):
    path.write_bytes(data)
    return sc.digest(data)


def fixtures(stage, runs, split):
    """Build a sealed toy report in the same format as the primary scorer."""
    base = stage / split
    base.mkdir(mode=0o700)
    (base / "inputs").mkdir(mode=0o700)
    pairs = [(("ল",), ("ল",)), (("৫",), ("5",)), ((), ("খ",)), ((), ()),
             (("৩",), ()), (("এ", "০১"), ("এ", "০১"))]
    examples = [example(a, b, index=(split, i)) for i, (a, b) in enumerate(pairs)]
    refs = [dict(ref, group=str(i % 2)) for i, (ref, _) in enumerate(examples)]
    items = [{k: r[k] for k in sc.ev.IDENTITY} for r in refs]
    blind = write(base / "inputs/manifest.jsonl", b"".join(map(sc.pack, items)))
    labels = write(base / "manifest.jsonl", b"".join(map(sc.pack, refs)))
    cfg = dict(images=6, groups=2, words=5, blanks=2, inputs_sha256=blind, manifest_sha256=labels)
    summaries, timing, metrics = {}, {}, {}
    for i, arm in enumerate(sc.ARMS):
        folder = runs / f"spacing40-{split}-{arm}"
        folder.mkdir(mode=0o700)
        rows = [deepcopy(row) for _, row in examples]
        for row in rows:
            for word in row["words"]:
                word["score"] -= i/20
        raw = b"".join(map(sc.pack, rows))
        projected = b"".join(sc.pack(dict(r, words=obs["words"])) for r, obs in zip(items, rows, strict=True))
        timing[arm] = dict(regions=5, gaps=6, observations_sha256=write(folder / "observations.jsonl", raw),
                           predictions_sha256=sc.digest(projected))
        info = dict(arm=arm, input_sha256=blind, n=6, **timing[arm])
        summaries[arm] = write(folder / "summary.json", sc.pack(info))
        metrics[arm] = dict(all=dict(images=6, gold=5, blank=2, emitted=5, missed=1, extra=1,
                                    wrong=1, localized_exact=3, line_joint=2))
    return cfg, dict(receipt=dict(split=split, summaries=summaries), metrics=metrics, timing=timing)


class Binding(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stage = self.root / "stage"
        self.runs = self.root / "runs"
        self.model = self.root / "heads.json"
        self.stage.mkdir(mode=0o700)
        self.runs.mkdir(mode=0o700)
        splits, self.reports = {}, {}
        for split in ("fit", "test"):
            splits[split], self.reports[split] = fixtures(self.stage, self.runs, split)
        pin = write(self.stage / "summary.json", sc.pack(dict(splits=splits)))
        patcher = patch.object(sc, "STAGE", pin)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.args = {}
        for split, data in self.reports.items():
            data["receipt"]["stage"] = pin
            report = self.root / f"{split}.json"
            self.args[split] = self.stage, self.runs, report, write(report, sc.pack(data))

    def test_reject_scope_metadata_and_unapproved_inputs(self):
        with self.assertRaisesRegex(ValueError, "scope"):
            sc.load(*self.args["test"], "fit")
        with self.assertRaisesRegex(ValueError, "Unapproved"):
            sc.load(*self.args["fit"][:3], "0"*64, "fit")
        data = self.reports["fit"]
        data["timing"]["parent"]["regions"] += 1
        stage, runs, report, _ = self.args["fit"]
        revised = write(report, sc.pack(data))
        with self.assertRaisesRegex(ValueError, "Observer"):
            sc.load(stage, runs, report, revised, "fit")

    def test_reject_changed_observations_and_projection(self):
        folder = self.runs / "spacing40-fit-parent"
        path = folder / "observations.jsonl"
        raw = path.read_bytes()
        write(path, raw + b"\n")
        with self.assertRaisesRegex(ValueError, "observations"):
            sc.load(*self.args["fit"], "fit")
        write(path, raw)
        summary = folder / "summary.json"
        info = sc.parse(summary.read_bytes())
        data = self.reports["fit"]
        info["predictions_sha256"] = data["timing"]["parent"]["predictions_sha256"] = "0"*64
        data["receipt"]["summaries"]["parent"] = write(summary, sc.pack(info))
        stage, runs, report, _ = self.args["fit"]
        with self.assertRaisesRegex(ValueError, "Prediction mismatch"):
            sc.load(stage, runs, report, write(report, sc.pack(data)), "fit")

    def test_wrong_model_refused_before_loading_test(self):
        write(self.model, b"{}")
        with patch.object(sc, "load") as load, self.assertRaisesRegex(ValueError, "Unapproved"):
            sc.score(*self.args["test"], self.model, "0"*64)
        load.assert_not_called()

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_five_separate_fits_then_locked_scoring(self):
        stage, runs, report, sha = self.args["fit"]
        # No test paths are needed when fitting.
        (stage / "test").rename(stage / "hidden")
        first = sc.fit(stage, runs, report, sha, self.model)
        second = sc.fit(stage, runs, report, sha, self.root / "copy.json")
        self.assertEqual(first, second)
        with self.assertRaisesRegex(ValueError, "fresh"):
            sc.fit(stage, runs, report, sha, self.model)
        model = sc.parse(self.model.read_bytes())
        self.assertEqual(set(model["heads"]), set(sc.ARMS))
        for unit in ("word", "line"):
            self.assertEqual(len({sc.pack(h[unit]) for h in model["heads"].values()}), 5)
        (stage / "hidden").rename(stage / "test")
        result = sc.score(*self.args["test"], self.model, first["model_sha256"])
        for arm in sc.ARMS:
            counts = result["results"][arm]["scopes"]["all"]["counts"]
            self.assertEqual((counts["emitted"], counts["exact"], counts["missed"]), (5, 2, 1))
        self.assertNotIn(b'"box"', sc.pack(result))
        self.assertNotIn(b'"weights"', sc.pack(result))


if __name__ == "__main__":
    unittest.main()
