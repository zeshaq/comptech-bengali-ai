"""Checks for the Blur 111 stage builder and the two thin wrappers around frozen code."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import blur111_stage as stage
from ink import Line

TORCH = importlib.util.find_spec("torch") is not None
ALPHABET = "ab,."
LOOKUP = {c: i + 1 for i, c in enumerate(ALPHABET)}


def line(words, gap=14, tail=True):
    """Dark blocks for words on white, each with its tight box. The last block may carry a thin tail below."""
    image = Image.new("L", (30 + 60 * len(words), 48), 255)
    draw, labels, x = ImageDraw.Draw(image), [], 12
    for text in words:
        draw.rectangle((x, 12, x + 39, 31), fill=0)
        box = [x, 12, x + 40, 32]
        if tail and text == words[-1]:
            draw.line((x + 39, 32, x + 39, 35), fill=0)
            box[3] = 36
        labels.append(dict(box=box, text=text))
        x += 40 + gap
    return np.asarray(image), labels


def write_stage(root, rows, version="printed-words-1"):
    """A tiny stage in the frozen layout: one training split and one development split."""
    splits = {}
    for split, items in rows.items():
        folder = root / split / "inputs"
        folder.mkdir(parents=True)
        blind, labels = [], []
        for pixels, words in items:
            raw = stage.blur(pixels, 0)[1]
            name = sha256(raw).hexdigest()
            (folder / (name + ".png")).write_bytes(raw)
            identity = dict(id=name, image_sha256=name, img=name + ".png", width=pixels.shape[1], height=pixels.shape[0])
            blind.append(identity)
            labels.append(dict(identity, blank=not words, label=" ".join(w["text"] for w in words), words=words))
        (folder / "manifest.jsonl").write_bytes(b"".join(map(stage.encode, blind)))
        (root / split / "manifest.jsonl").write_bytes(b"".join(map(stage.encode, labels)))
        splits[split] = dict(images=len(items), inputs_sha256=stage.digest(folder / "manifest.jsonl"),
                             manifest_sha256=stage.digest(root / split / "manifest.jsonl"))
    (root / "summary.json").write_bytes(stage.encode(dict(version=version, smoke=False, alphabet=ALPHABET,
                                                         splits=splits)))
    return stage.digest(root / "summary.json")


class Builder(unittest.TestCase):
    def test_constants_match_the_protocol(self):
        self.assertEqual((stage.LOW, stage.HIGH, stage.SHARE, stage.SHRINK), (0.5, 1.2, 0.5, 1.12))
        self.assertEqual({k: v[1] for k, v in stage.SOURCES.items()},
                         dict(words="printed-words-1", syllables="printed-syllables-1"))
        self.assertEqual(stage.SOURCES["words"][0], "3cfab00d70b28e72713e5d567065927788733ef632c1a337ad6225d7845a925a")
        self.assertEqual(stage.SOURCES["syllables"][0],
                         "9c469a6d82cf938019f365e9f7ef7cce5ae8a3b2a300af9c642180b0455438c8")

    def test_treatment_is_a_fixed_draw_on_the_line_identity(self):
        names = ["%064x" % i for i in range(4000)]
        radii = [stage.treatment(n) for n in names]
        self.assertEqual(radii, [stage.treatment(n) for n in names])
        chosen = [r for r in radii if r is not None]
        self.assertTrue(1880 < len(chosen) < 2120)
        self.assertTrue(all(0.5 <= r <= 1.2 and round(r, 2) == r for r in chosen))
        self.assertTrue(min(chosen) < 0.52 and max(chosen) > 1.18)
        thirds = [sum(lo <= r < hi for r in chosen) for lo, hi in ((0.5, 0.733), (0.733, 0.967), (0.967, 1.21))]
        self.assertTrue(all(abs(t - len(chosen) / 3) < 80 for t in thirds), thirds)

    def test_fits_follows_the_loaders_rules(self):
        pixels, words = line(["ab", "a,"])
        self.assertTrue(stage.fits(pixels, words, LOOKUP))
        soft = stage.blur(pixels, 1.0)[0]
        self.assertTrue(stage.fits(soft, words, LOOKUP))
        self.assertLess(Line.observe(soft).extent[3], Line.observe(pixels).extent[3])  # the thin tail faded
        joined = stage.blur(line(["ab", "a,"], gap=2)[0], 2.5)[0]
        self.assertFalse(stage.fits(joined, line(["ab", "a,"], gap=2)[1], LOOKUP))  # the gap closed
        self.assertFalse(stage.fits(np.full((48, 150), 255, np.uint8), words, LOOKUP))  # no ink for a labelled line
        self.assertTrue(stage.fits(np.full((48, 150), 255, np.uint8), [], LOOKUP))
        self.assertFalse(stage.fits(pixels, [], LOOKUP))
        long = [dict(words[0], text="ab" * 9), words[1]]  # 18 characters cannot align on a short word image
        self.assertFalse(stage.fits(pixels, long, LOOKUP))

    def test_blur_is_the_gaussian_of_the_line_and_a_lossless_png(self):
        pixels = line(["ab"])[0]
        soft, raw = stage.blur(pixels, 0.8)
        self.assertEqual(soft.tobytes(), Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(0.8)).tobytes())
        import io
        with Image.open(io.BytesIO(raw)) as image:
            self.assertEqual((image.format, image.mode, image.tobytes()), ("PNG", "L", soft.tobytes()))

    def build(self, rows, kind="words", version="printed-words-1"):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        expected = write_stage(folder / "source", rows, version)
        saved = dict(stage.SOURCES)
        self.addCleanup(lambda: (stage.SOURCES.clear(), stage.SOURCES.update(saved)))
        stage.SOURCES[kind] = (expected, version)
        return folder, stage.build(folder / "source", folder / "out", kind)

    def test_a_built_stage_keeps_labels_and_blurs_only_chosen_training_lines(self):
        train = [line(["ab", "a,"], gap=14 + i) for i in range(40)] + [(np.full((48, 150), 255, np.uint8), [])]
        dev = [line(["a.", "ba"], gap=20 + i) for i in range(5)]
        folder, report = self.build(dict(train=train, dev=dev))
        source, out = folder / "source", folder / "out"
        self.assertEqual(report["summary_sha256"], stage.digest(out / "summary.json"))
        config = json.loads((out / "summary.json").read_bytes())
        self.assertEqual(config["blur111"]["counts"], report["counts"])
        counts = report["counts"]
        self.assertEqual(counts["sharp_lines"] + counts["blurred_lines"] + counts.get("kept_lines", 0), 41)
        self.assertTrue(10 < counts["blurred_lines"] < 31)
        old = [json.loads(r) for r in (source / "train" / "manifest.jsonl").read_bytes().splitlines()]
        new = [json.loads(r) for r in (out / "train" / "manifest.jsonl").read_bytes().splitlines()]
        blind = [json.loads(r) for r in (out / "train" / "inputs" / "manifest.jsonl").read_bytes().splitlines()]
        record = [json.loads(r) for r in (out / "treatment.jsonl").read_bytes().splitlines()]
        self.assertEqual(sha256((out / "treatment.jsonl").read_bytes()).hexdigest(), report["treatment_sha256"])
        self.assertEqual(len(old), len(new))
        changed = 0
        for a, b, c, r in zip(old, new, blind, record, strict=True):
            self.assertEqual([a[k] for k in ("blank", "label", "words", "width", "height")],
                             [b[k] for k in ("blank", "label", "words", "width", "height")])
            self.assertEqual({k: b[k] for k in c}, c)
            self.assertEqual((r["source"], r["id"], r["radius"]), (a["id"], b["id"], stage.treatment(a["id"])))
            raw = (out / "train" / "inputs" / b["img"]).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), b["id"])
            before = (source / "train" / "inputs" / a["img"]).read_bytes()
            if r["blurred"]:
                changed += 1
                pixels = np.asarray(Image.open(source / "train" / "inputs" / a["img"]))
                self.assertEqual(raw, stage.blur(pixels, r["radius"])[1])
                # A pure white blank line is the same after any blur. Every line with ink changes.
                self.assertEqual(b["id"] == a["id"], a["blank"])
            else:
                self.assertEqual(raw, before)
        self.assertEqual(changed, counts["blurred_lines"])
        self.assertEqual(len(list((out / "train" / "inputs").iterdir())), 42)
        for name in ("manifest.jsonl", "inputs/manifest.jsonl"):
            self.assertEqual((out / "dev" / name).read_bytes(), (source / "dev" / name).read_bytes())
        self.assertEqual(config["splits"]["dev"], json.loads((source / "summary.json").read_bytes())["splits"]["dev"])
        again = Path(self.enterContext(tempfile.TemporaryDirectory())) / "again"
        self.assertEqual(stage.build(source, again, "words")["summary_sha256"], report["summary_sha256"])

    def test_a_chosen_line_that_no_longer_fits_stays_sharp(self):
        # Forty near-touching lines with distinct pixels: a one-pixel mark moves along the top edge.
        train = []
        for i in range(40):
            pixels, words = line(["ab", "a,"], gap=1)
            pixels = pixels.copy()
            pixels[2, 3 + i] = 200
            train.append((pixels, words))
        folder, report = self.build(dict(train=train))
        counts = report["counts"]
        self.assertGreater(counts["kept_lines"], 5)
        self.assertEqual(counts["kept_lines"] + counts["sharp_lines"] + counts.get("blurred_lines", 0), 40)
        record = [json.loads(r) for r in (folder / "out" / "treatment.jsonl").read_bytes().splitlines()]
        self.assertTrue(all(r["id"] == r["source"] for r in record if not r["blurred"]))
        self.assertEqual(sum(r["radius"] is not None and not r["blurred"] for r in record), counts["kept_lines"])

    def test_a_changed_source_or_a_used_destination_is_refused(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write_stage(folder / "source", dict(train=[line(["ab"])]))
        with self.assertRaisesRegex(ValueError, "frozen source"):
            stage.build(folder / "source", folder / "out", "words")
        self.assertFalse((folder / "out").exists())


@unittest.skipUnless(TORCH, "needs the training environment")
class Wrappers(unittest.TestCase):
    def test_the_trainer_changes_only_the_stage_and_the_seed(self):
        import scratch_data
        import train_blur111 as train
        self.assertEqual(train.SEEDS, (1217, 1218, 1219))
        self.assertEqual(train.STAGES["control"], (scratch_data.FULL, stage.SOURCES["syllables"][0]))
        self.assertEqual(train.STAGES["control"][0], stage.SOURCES["words"][0])
        self.assertEqual(train.STAGES["blur"], ("c33010e7efa6748c5fdca1855efc9eec8efeae6e60bcfb11d1a4323989865d8f",
                                                "05d3abc69d21e6352abd71c9f7e6066aaf2de3bdc05ed106038abbec7393e9fa"))
        here = Path(train.__file__).resolve().parent
        self.assertTrue(all(stage.digest(here / name) == pin for name, pin in train.PINS.items()))
        self.assertEqual(set(train.PINS), {"train_scratch.py", "scratch_data.py", "supplement.py", "scratch_net.py",
                                           "ink.py"})
        for arm in ("control", "blur"):
            a, b = (vars(train.plan(arm, seed, Path("/d"), Path("/e"), Path("/o"))) for seed in (1217, 1219))
            self.assertEqual(a, b)
            self.assertEqual((a["epochs"], a["boundary_epochs"], a["batch"], a["lr"], a["extension"]),
                             (20, 6, 192, .0015, "syllables"))
            self.assertEqual((a["expected"], a["added"]), (train.STAGES[arm][0], ["/e", train.STAGES[arm][1]]))
        with self.assertRaises(ValueError):
            train.plan("blur", 1220, Path("/d"), Path("/e"), Path("/o"))

    def test_the_observer_accepts_only_a_fit_listed_in_the_pinned_lock(self):
        import observe_blur111 as observe
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        lock = folder / "models.lock"
        lock.write_text(json.dumps(dict(version="blur111-models-1", models={"blur-1218": dict(model_sha256="a" * 64)})))
        pin = stage.digest(lock)
        observe.listed(lock, pin, "blur-1218", "a" * 64)
        for bad in ((lock, "0" * 64, "blur-1218", "a" * 64), (lock, pin, "blur-1218", "b" * 64),
                    (lock, pin, "control-1218", "a" * 64), (lock, pin, "syllable-27", "a" * 64)):
            with self.assertRaises(ValueError):
                observe.listed(*bad)
        self.assertEqual((observe.frozen.TAG, observe.frozen.BATCH), ("syllable-27", 32))


if __name__ == "__main__":
    unittest.main()
