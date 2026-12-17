"""Synthetic CPU checks only. No lab inventory, model or earlier source data needed."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageChops

if __package__:
    from . import type63_fields as t
else:
    import type63_fields as t


def synthetic(script):
    spec = next(row for row in t.design() if row["script"] == script)
    raw = list("0213141516171"[:spec["length"]])
    raw[spec["focus"]] = str(spec["protected"])
    return dict(spec, labels=t.variants(spec, raw))


class Guards(unittest.TestCase):
    def test_inventories(self):
        with patch.object(t.prior, "guards", return_value=t.inventory()) as initial, \
             patch.object(t.prior.t.sy, "exclusions", return_value=({t.key("fake")}, {})) as extra:
            result = t.history(Path("unused"))
            initial.assert_called_once_with(Path("unused"))
            self.assertEqual({str(paths[0].relative_to("unused")): pin
                              for (paths, pin), _ in extra.call_args_list}, t.EXTRA)
            self.assertEqual(result["pixels"], {t.key("fake")})
            self.assertEqual(result["crops"], set())

    def test_split(self):
        pool = t.inventory()
        counts = Counter()
        for i in range(1201, 1456):
            raw = "0"+str(i)
            for split, band in (("train", range(112)), ("dev", range(128, 240))):
                literal, plain = (sha256(v.encode()).digest()[0] in band for v in (raw, str(i)))
                counts[split, literal, plain] += 1
                self.assertEqual(t.admissible("a"+raw.translate(t.old.BENGALI)+"B", pool, split),
                                 literal and plain)
        self.assertEqual(len(counts), 8)
        for s in ("", "AZ", "01.3", "9"*25, "৪३", None):
            self.assertFalse(t.admissible(s, pool, "train"))
        with self.assertRaises(KeyError):
            t.admissible("1", pool, "eval")

    def test_reject_aliases_case_and_script(self):
        label = next(s for i in range(1201, 1456) if
                     t.admissible(s := "a০"+str(i)+"B", t.inventory(), "train"))
        raw = t.old.numeric(label)
        bn = raw.zfill(24).translate(t.old.BENGALI)
        for name, spelling in (("words", bn), ("labels", label.lower().translate(t.old.ASCII)),
                               ("labels", label.upper().translate(t.old.BENGALI)),
                               ("values", raw.zfill(22)), ("aliases", raw[1:]),
                               ("families", "#"+raw[1:])):
            pool = t.inventory()
            pool[name].add(t.key(spelling))
            self.assertFalse(t.admissible(label, pool, "train"))
        self.assertEqual(len(t.keys(label)["aliases"]), 25-len(raw[1:]))
        self.assertEqual(t.keys(label)["families"], {t.prior.t.spacing.family(label)})


class Assignment(unittest.TestCase):
    def test_balanced_and_complete(self):
        rows = t.design()
        self.assertEqual(len({r["group"] for r in rows}), 480)
        self.assertEqual(len({(r["script"], r["protected"], r["length"], r["latin_weight"],
                               r["bengali_weight"]) for r in rows}), 480)
        self.assertEqual(Counter(r["protected"] for r in rows), {i: 48 for i in range(10)})
        self.assertEqual(Counter((r["size"], r["ink"]) for r in rows),
                         {(x, y): 120 for x in (25, 39) for y in (24, 120)})
        for script in t.old.SCRIPTS:
            group = [r for r in rows if r["script"] == script]
            self.assertEqual(sum(r["leading"] for r in group), 30)
            self.assertEqual(sum(r["role"] == "left" for r in group), 60)
            if script in ("alternating", "block"):
                self.assertEqual(sum(r["bengali"][r["focus"]] for r in group), 60)
        for r in rows:
            p, (common, near, far, extra) = r["focus"], r["slots"]
            self.assertEqual(len(set(r["slots"])), 4)
            self.assertTrue(min(r["slots"]) >= 2 and max(r["slots"]) < r["length"])
            self.assertTrue(all(abs(p-i) > 1 for i in (common, far, extra)))
            self.assertEqual(near, p+(1 if r["role"] == "right" else -1))
            self.assertEqual(r["bengali"][near], r["bengali"][far])
            edits = t.edits(r)
            self.assertEqual(edits["remote"][far], edits["adjacent"][near])
            self.assertEqual(edits["remote"][common], edits["adjacent"][common])
            self.assertEqual(len(set(edits["four"].values())), 4)
            self.assertTrue(edits[r["retained"]].items() <= edits["four"].items())

    def test_collision_redraw_preserves_assignment(self):
        used, reserved, pool = t.inventory(), t.inventory(), t.inventory()
        requested = t.sample(t.design()[0], pool, reserved)
        ref, _ = list(t.render(requested))[-1]
        pool["crops"].add(ref["crop_sha256"])
        with self.assertRaisesRegex(t.Redraw, "crops"):
            t.accept(requested, pool, used)
        self.assertFalse(any(used.values()))
        rejected = []
        actual, output = t.accepted(requested, pool, reserved, used, rejected)
        self.assertEqual(rejected, [dict(reason="crops", source=requested)])
        for k in set(requested)-{"labels", "attempt", "trial"}:
            self.assertEqual(actual[k], requested[k])
        self.assertEqual(len(used["crops"]), len(output))
        self.assertTrue({t.old.family(s) for s in requested["labels"].values()}.isdisjoint(used["families"]))


class Rendering(unittest.TestCase):
    def test_ink_and_frames(self):
        paper = Image.new("L", (40, 40), 240)
        with self.assertRaisesRegex(t.Redraw, "faint"):
            t.measure(paper, paper, "00")
        field = paper.copy()
        field.paste(25, (8, 8, 22, 22))
        with self.assertRaisesRegex(t.Redraw, "ctc_frames"):
            t.measure(field, paper, "0"*9)
        field.paste(25, (0, 8, 22, 22))
        with self.assertRaisesRegex(t.Redraw, "clipped"):
            t.measure(field, paper, "1")

    def test_active_fonts_normalized_width_and_pixels(self):
        for name, count in (("ascii", 32), ("bengali", 52), ("alternating", 64), ("block", 64)):
            source = synthetic(name)
            rows = list(t.render(source))
            self.assertEqual(len(rows), count)
            self.assertEqual(len({r["crop_sha256"] for r, _ in rows}), count)
            self.assertEqual(len({r["image_sha256"] for r, _ in rows}), count)
            self.assertEqual(len({(r["width"], r["height"], r["baseline"]) for r, _ in rows}), 1)
            target = round(.85*min(r["normalized_width"] for r, _ in rows[::2]))
            for ref, raw in rows:
                self.assertEqual(ref["target_width"], target)
                self.assertEqual(ref["image_sha256"], sha256(raw).hexdigest())
                self.assertEqual(ref["img"], ref["id"]+".png")
                image = Image.open(BytesIO(raw))
                bg = Image.new("L", image.size, image.getpixel((0, 0)))
                self.assertEqual(ref["words"][0]["box"], list(ImageChops.difference(image, bg).getbbox()))
                line = t.ink.Line.observe(np.asarray(image))
                crop, frames = line.word(line.extent)
                self.assertEqual(sha256(crop.tobytes()).hexdigest(), ref["crop_sha256"])
                self.assertEqual(frames, ref["frames"])
                self.assertEqual(ref["slots"], list(t.edits(source)[ref["view"]]))
                self.assertEqual(ref["face"] is None, name == "bengali" and ref["view"] == "number")
                self.assertEqual(ref["bengali_face"] is None, name == "ascii")
                expected = [ref["bengali_face"] if c in t.old.vocabulary.BN_DIGITS else ref["face"]
                            for c in ref["label"]]
                self.assertEqual([(i, r["font"]) for r in ref["runs"] for i in range(r["start"], r["end"])],
                                 list(enumerate(expected)))
            for (a, _), (b, _) in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual((a["width_mode"], b["width_mode"]), t.WIDTHS)
                for k in ("view", "face", "bengali_face", "label", "runs"):
                    self.assertEqual(a[k], b[k])
                self.assertLessEqual(20*b["normalized_width"], 19*a["normalized_width"])

    def test_invalid_replay_stops_before_staging(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            (path/"summary.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "summary"):
                t.stage(path, path, "0"*64)
            self.assertFalse((path/"inputs").exists())


if __name__ == "__main__":
    unittest.main()
