"""Invented solid-ink bands only. No model, external panel or historical outputs."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import print_review81_metrics_test as artificial, print_support91_metrics as metrics
else:
    import print_review81_metrics_test as artificial
    import print_support91_metrics as metrics


def decisions(obs, scores, budget):
    rows = []
    for o, (a, b) in zip(obs, scores, strict=True):
        risk = dict(confidence=metrics.confidence(o["words"]), output=a, visual=b)
        rows.append(dict(id=o["id"], risk=risk, accept=dict.fromkeys(metrics.METHODS, True)))
    for key in metrics.RANKED:
        # Independent tie break by stable digest order.
        for d in sorted(rows, key=lambda r: r["risk"][key], reverse=True)[:budget]:
            d["accept"][key] = False
    return rows


def fixture(root):
    """Build two complete groups, including a well-located empty token and one faint missing band."""
    panel = metrics.study.panel.old
    images = root/"inputs"
    images.mkdir()
    entries, pages, names = {}, {}, {}
    for stock, group in ((True, "invented-z"), (False, "invented-a")):
        cfg = dict(group=group, dimensions=(208, 32), ruled=stock,
                   order=["target", "bn", "mixed", "en", "amount", "negative"])
        rows, _, _, stream, _ = artificial.fixture(stock, stock)
        bands = {}
        for j, ref, item in rows:
            key = item["id"]
            name = ("z/" if stock else "a/")+key
            words = json.loads(stream[j])["words"]
            img, _ = panel.canvas(dict(cfg, paper=ref["paper"]), ref["kind"])
            ink = 20+len(entries)
            if name == "a/amount-uneven":
                ink, words = img.getpixel((0, 0))-1, []
            if name == "a/amount-middle":
                words[-1].update(text="", score=1)
            if name == "z/amount-compact":
                words[-1]["score"] = 0.99
            if name == "z/target-compact_one":
                words[1]["score"] = nextafter(0.99, 0.0)
            for w in ref["words"]:
                img.paste(ink, w["box"])
            buf = BytesIO()
            img.save(buf, format="PNG")
            raw = buf.getvalue()
            ident = sha256(raw).hexdigest()
            (images/(ident+".png")).write_bytes(raw)
            inp = dict(id=ident, image_sha256=ident, img=ident+".png", width=208, height=32)
            ref.update(**inp, group=group)
            bands[ref["kind"], ref["view"]] = img, ref
            array = np.asarray(img)
            robust = metrics.study.m.robust_ink
            line = robust.RobustLine.observe(array)
            borders = {(w["box"][2], v["box"][0]) for w, v in zip(words, words[1:])}
            gaps = [[x, y, 0.0 if (x, y) in borders else -1.0] for x, y in line.gaps]
            obs = dict(inp, words=words, contrast=int(array.max())-int(array.min()),
                       gaps=gaps, extent=list(line.extent))
            robust.measured(raw, inp, obs)
            entries[ident] = (ref, inp, obs)
            names[ident] = name
        pages[group] = [panel.page_map(cfg, bands, s, c) for c in panel.k.CODES for s in panel.k.VIEWS]
    groups = {k: [] for k in pages}
    observations, order = [], {}
    for j, ident in enumerate(sorted(entries)):
        ref, inp, obs = entries[ident]
        groups[ref["group"]].insert(0, (j, ref, inp))
        observations.append(obs)
        order[names[ident]] = j
    scores = [(0.0, 0.0)]*len(order)
    scores[order["z/target-compact_two"]] = (0.95, 0.95)
    scores[order["a/amount-uneven"]] = (0.9, 0.0)
    scores[order["z/bn-compact"]] = (0.0, 0.9)
    return groups, pages, observations, decisions(observations, scores, 2), order


class Anonymous(unittest.TestCase):
    def test_confidence(self):
        self.assertEqual(metrics.confidence([]), 0.0)
        self.assertEqual(metrics.confidence([dict(text="", score=1.0)]), 1.0)
        self.assertEqual(metrics.confidence([dict(text="a", score=1), dict(text="০২", score=.99)]), 1-.99)
        for bad in (True, -0.01, float("nan"), 1.01):
            with self.assertRaises(ValueError):
                metrics.confidence([dict(text="1", score=bad)])

    def test_full_budget_and_digest_ties(self):
        obs = [dict(id=f"{j:064x}", words=[]) for j in range(10752)]
        pred = decisions(obs, [(0.25, 0.8)]*len(obs), 1075)
        stats = metrics.validate(obs, pred)
        for key in metrics.RANKED:
            self.assertEqual((stats[key]["tied"], stats[key]["tied_referred"]), (10752, 1075))
            pred[1074]["accept"][key], pred[1075]["accept"][key] = True, False
            with self.assertRaisesRegex(ValueError, "rank"):
                metrics.validate(obs, pred)
            pred[1074]["accept"][key], pred[1075]["accept"][key] = False, True
        for bad in (obs[:-1], obs[::-1], [obs[1], *obs[1:]]):
            with self.assertRaises(ValueError):
                metrics.validate(bad, pred)
        for update in (dict(id=obs[1]["id"]), dict(accept=dict(pred[0]["accept"], all=False)),
                       dict(accept=dict(pred[0]["accept"], visual=0)), dict(extra=0),
                       *(dict(risk=dict(pred[0]["risk"], output=p))
                         for p in (False, float("inf"), 1.01, -1., float("nan"))),
                       dict(risk=dict(pred[0]["risk"], confidence=0.1))):
            with self.assertRaises(ValueError):
                metrics.validate(obs, [dict(pred[0], **update), *pred[1:]])

    def test_calibration_edges_and_empty_bins(self):
        values = [0., nextafter(.1, 0.), .1, .3, .9, 1.]
        labels = [0, 1, 0, 1, 1, 0]
        result = metrics.calibration(labels, values)
        self.assertEqual([b["bands"] for b in result["bins"]], [2, 1, 0, 1, 0, 0, 0, 0, 0, 2])
        self.assertIsNone(result["bins"][2]["observed"])
        self.assertIsNone(result["bins"][2]["mean_risk"])
        self.assertEqual(result["bins"][9]["observed"], .5)
        self.assertEqual(result["bins"][0]["mean_risk"], values[1]/2)
        self.assertAlmostEqual(result["brier"], np.mean(np.square(np.subtract(values, labels))))
        for bad in ([], labels[:-1], [True]*6, [2]*6):
            with self.assertRaises(ValueError):
                metrics.calibration(bad, values)


class Evidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.groups, self.pages, self.obs, self.pred, self.ids = fixture(self.root)
        population = patch.multiple(metrics, GROUPS=2, REFER=2)
        population.start()
        self.addCleanup(population.stop)

    def score(self):
        return metrics.score(self.root, self.groups, self.pages, self.obs, self.pred)

    def labels(self):
        return metrics.labeled(self.root, self.groups, self.pages, self.obs)

    def test_fixed_target_and_extra_with_failed_fields(self):
        snapshot = deepcopy((self.obs, self.pred))
        y = self.labels()
        expected = {"z/amount-compact", "z/target-compact_two", "z/target-compact_one", "z/bn-compact",
                    "a/amount-uneven", "a/amount-middle"}
        self.assertEqual({k for k, i in self.ids.items() if y[i]}, expected)
        self.assertTrue(all(type(v) is int for v in y))
        report = self.score()
        self.assertEqual(snapshot, (self.obs, self.pred))
        text = json.dumps(report, sort_keys=True, allow_nan=False)
        for private in ("invented-z", "BX-04", self.obs[0]["id"]):
            self.assertNotIn(private, text)
        base = report["methods"]["all"]
        u = base["unique"]
        self.assertEqual((u["bands"], u["words"], u["fields"], u["correct_fields"]), (42, 168, 24, 18))
        self.assertEqual((u["failed_fields"], u["extra_claims"], u["unflagged"], u["unflagged_bands"]),
                         (6, 2, 8, 6))
        self.assertEqual((u["extra_unmatched"], u["extra_nonnumeric"], u["high_wrong_bands"]), (1, 1, 4))
        split = base["bands_by"]["target/shape/two"]
        self.assertEqual((split["joined_fields"], split["failed_fields"], split["extra_claims"],
                          split["unflagged"], split["unflagged_bands"]), (2, 2, 1, 3, 1))
        self.assertEqual(base["fields_by"]["role/code"]["script_only"], 1)
        self.assertEqual(base["fields_by"]["role/stock"]["fields"], 4)
        self.assertEqual(base["fields_by"]["leading/yes"]["fields"], 16)
        self.assertEqual(base["bands_by"]["target/script/ascii"]["fields"], 12)
        self.assertEqual(base["bands_by"]["spacing/middle"]["high_wrong_bands"], 0)
        self.assertEqual(base["bands_by"]["spacing/uneven"]["high_wrong_bands"], 1)
        for m, c in report["calibration"].items():
            self.assertEqual((c["issues"], c["bands"]), (6, 42))
            brier = sum((d["risk"][m]-v)**2 for d, v in zip(self.pred, y, strict=True))/42
            self.assertAlmostEqual(c["brier"], brier)

    def test_opposite_movements_and_fixed_denominators(self):
        report = self.score()
        for k in metrics.RANKED:
            m = report["methods"][k]
            self.assertEqual((m["unique"]["referred"], m["unique"]["fields"], m["pages"]["pages"]), (2, 24, 32))
        for key, expected in (("output", (3, 1)), ("visual", (4, 0))):
            u = report["methods"][key]["unique"]
            self.assertEqual((u["failed_fields"], u["extra_claims"]), expected)
        pair = report["paired"]["visual-output"]
        self.assertEqual((pair["unique"]["unflagged_gained"], pair["unique"]["unflagged_lost"]), (1, 1))
        self.assertEqual(pair["fields_by"]["role/number"]["failed_fields_gained"], 1)
        self.assertEqual(pair["bands_by"]["spacing/compact"]["unflagged_lost"], 1)
        self.assertEqual(pair["bands_by"]["spacing/uneven"]["unflagged_gained"], 1)
        self.assertEqual(pair["placed"]["unflagged_gained"], 4)
        self.assertEqual(report["primary"]["n"], 24)
        self.assertEqual(report["primary"]["delta_pp"], 0.)
        self.assertFalse(report["gates"]["advance"])

    def test_original_scoring_parity(self):
        # Use the original study 81 group loop with just one selective method.
        prior = metrics.review
        old = prior.Tables()
        stream = [json.dumps({k: o[k] for k in metrics.study.ink.KEYS | {"words"}}).encode() for o in self.obs]
        flags = [dict.fromkeys(prior.RULES, True) | {"joint": p["accept"]["visual"]} for p in self.pred]
        for key in self.groups:
            prior.group(self.root, self.groups[key], self.pages[key], stream, flags, old)
        report = self.score()
        self.assertEqual(report["baseline"], old.baseline)
        for name, original in (("visual", "joint"), ("all", "all")):
            for cut in prior.CUTS:
                actual = report["methods"][name][cut]
                for k, value in old.methods[original][cut].items():
                    self.assertEqual(actual[k], value, (name, cut, k))

    def test_split_ink_with_exact_matched_text(self):
        # At exactly 0.5 IoU the first prediction reads correctly. Its second
        # fragment still touches real ink, so it cannot be an isolated field.
        ref = dict(group="invented", paper="strong", kind="amount", view="compact",
                   blank=False, words=[artificial.word("02", 5, 45)], roles=["number"], code_indices=[])
        boxes = [artificial.word("02", 5, 25), artificial.word("2", 29, 45)]
        img, _ = metrics.study.panel.old.canvas(dict(ref, dimensions=(208, 32)), "amount")
        for w in boxes:
            img.paste(20, w["box"])
        buf = BytesIO()
        img.save(buf, format="PNG")
        ident = sha256(buf.getvalue()).hexdigest()
        item = dict(id=ident, img=ident+".png", image_sha256=ident, width=208, height=32)
        (self.root/"inputs"/item["img"]).write_bytes(buf.getvalue())
        obs = dict(item, words=boxes, gaps=[[25, 29, 0.]], extent=[5, 6, 45, 20],
                   contrast=img.getpixel((0, 0))-20)
        _, _, _, raw, fields = metrics._evidence(self.root, dict(ref, **item), item, obs)
        self.assertEqual((raw["correct_words"], raw["correct_fields"], fields[0]["split_fields"]), (1, 0, 1))
        self.assertEqual((raw["extra_claims"], raw["unflagged"], raw["high_wrong_bands"]), (1, 2, 1))

    def test_withholding_control_blocks_every_page_of_that_source(self):
        scores = [(0., 0.)]*42
        for k in ("z/negative-negative", "a/negative-negative"):
            scores[self.ids[k]] = (0., 1.)
        self.pred = decisions(self.obs, scores, 2)
        report = self.score()
        v = report["methods"]["visual"]
        self.assertEqual((v["unique"]["passed"], v["unique"]["fields"]), (40, 24))
        self.assertEqual((v["placed"]["referred"], v["pages"]["referred"]), (32, 32))
        self.assertEqual(v["placed"]["correct_words"], report["methods"]["all"]["placed"]["correct_words"])
        self.assertEqual((v["pages"]["passed"], v["pages"]["correct_pages"], v["pages"]["correct_words"]),
                         (0, 0, 0))
        self.assertEqual((v["pages"]["referred_fields"], v["pages"]["referred_words"]), (96, 672))

    def test_tamper_and_order(self):
        j = self.ids["a/bn-compact"]
        rows = self.groups["invented-a"]
        _, ref, item = next(row for row in rows if row[0] == j)
        for edit in ("gap", "logit", "prob", "box", "word", "id", "extent", "contrast"):
            obs = deepcopy(self.obs[j])
            if edit == "gap":
                obs["gaps"][0][0] += 1
            if edit == "logit":
                obs["gaps"][0][2] = -1.0
            if edit == "prob":
                obs["words"][0]["score"] = 1.2
            if edit == "box":
                obs["words"][0]["box"][0] += 1
            if edit == "word":
                obs["words"][0]["text"] = "123 456"
            if edit == "id":
                obs["id"] = "f"*64
            if edit == "extent":
                obs["extent"][0] += 1
            if edit == "contrast":
                obs["contrast"] = False
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                metrics._evidence(self.root, ref, item, obs)
        self.pred[0]["id"] = self.pred[1]["id"]
        with patch.object(metrics, "_measure") as measured, self.assertRaises(ValueError):
            self.score()
        measured.assert_not_called()
        self.pages["invented-z"][0]["pixel_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            self.labels()
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            self.labels()


class Paired(unittest.TestCase):
    def test_group_draws_use_sorted_keys_and_pool_before_division(self):
        rows = {f"sample-{i:03d}": [i % 9, i % 8, i % 5, i % 3, i % 11+9]
                for i in reversed(range(512))}
        groups = {k: [v]*len(metrics.RATES) for k, v in rows.items()}
        actual = metrics.estimate(groups)["visual-output"]["unflagged"]
        x = np.asarray([rows[k] for k in sorted(rows)])
        delta = x[:, 3]-x[:, 2]
        draws = np.random.Generator(np.random.PCG64(9101)).choice(512, size=(5000, 512))
        direct = 100*delta[draws].sum(axis=1)/x[:, 4][draws].sum(axis=1)
        self.assertEqual(actual["n"], x[:, 4].sum())
        self.assertEqual(actual["delta"], delta.sum())
        self.assertEqual(actual["up"], int((delta > 0).sum()))
        self.assertEqual(actual["interval_pp"], np.percentile(direct, [2.5, 97.5], method="linear").tolist())

    def test_gates_conjunction_and_strict_limit(self):
        contrast = {k: dict(delta=0) for k in metrics.RATES}
        contrast["unflagged"].update(delta=-1, interval_pp=[-2., -.01])
        self.assertTrue(metrics.gates(contrast)["advance"])
        for key in ("correct_fields", "correct_words", "correct_pages",
                    "failed_fields", "extra_claims", "high_wrong_bands"):
            bad = deepcopy(contrast)
            bad[key]["delta"] = -1 if key.startswith("correct") else 1
            self.assertFalse(metrics.gates(bad)["advance"])
        contrast["unflagged"]["interval_pp"][1] = 0.
        self.assertFalse(metrics.gates(contrast)["advance"])


if __name__ == "__main__":
    unittest.main()
