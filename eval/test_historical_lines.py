"""Invented in-memory labels and tiny synthetic JPEGs only."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import historical_lines as h


def fixtures(root):
    """Exercise the actual cardinalities without any source document or personal label."""
    categories = [tag for tag, n in h.CATEGORIES.items() for _ in range(n)]
    for part, size in (("notes", 46), ("r2", 124)):
        base = root / (part + "_lines")
        (base / "lines").mkdir(parents=True)
        with (base / "manifest.jsonl").open("x") as stream:
            for i in range(size):
                name = f"example-{part}-{i}"
                value = i - int(i in (1, 6, 36)) if part == "notes" else 46 + i
                image = f"lines/{name}.jpg"
                Image.new("RGB", (8, 8), (value,) * 3).save(base / image, quality=100)
                row = dict(id=name, kind="line", img=image, ref=f"invented label {i}",
                           v1_service_hyp="mock service", gt_conf="high")
                if part == "notes":
                    row["page"] = "a" + str(i // 5 % 9)
                    if i >= 36:
                        row["gt_conf"] = "medium"
                else:
                    row.update(page="b" + str(i % 14), cat=categories[i])
                    if i >= 98:
                        row["gt_conf"] = "med"
                print(json.dumps(row), file=stream)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "blind"
        self.root = Path(tmp.name) / "testsets"
        fixtures(self.root)

    def test_frozen_order_and_anonymous_staging(self):
        private, inputs = h.prepare(self.root)
        self.assertFalse(self.out.exists())
        self.assertEqual((private, inputs), h.stage(self.root, self.out))
        self.assertEqual(len(inputs), 170)
        self.assertEqual(len({r["id"] for r in inputs}), 170)
        self.assertEqual(len({r["image_sha256"] for r in inputs}), 167)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(len(list(self.out.iterdir())), 171)
        self.assertEqual([json.loads(s) for s in (self.out / "manifest.jsonl").read_bytes().splitlines()], inputs)
        for label, item in zip(private, inputs, strict=True):
            self.assertEqual(set(item), {"id", "img", "image_sha256"})
            self.assertNotIn("v1_service_hyp", label)
            self.assertRegex(item["id"], r"^[a-f0-9]{64}$")
            self.assertEqual(label["id"], item["id"])
            self.assertEqual(item["img"], item["id"] + ".jpg")
            self.assertEqual(sha256((self.out / item["img"]).read_bytes()).hexdigest(), item["image_sha256"])
        fake = [dict(r, hyp="", truncated=False) for r in inputs]
        results = h.score(private, fake)["script"]
        self.assertEqual(results["conflicts"]["lines"], 6)
        self.assertEqual(results["conflict_free"]["lines"], 164)
        self.assertEqual(results["high"]["lines"], 134)
        self.assertEqual(results["conflict_free_high"]["lines"], 129)
        self.assertEqual(results["r2"]["pages"], 14)
        self.assertEqual(sum(results["r2_" + k]["lines"] for k in h.CATEGORIES), 124)
        self.assertEqual(results["conflicts"]["disagreeing_pairs"], 0)
        fake[next(i for i, r in enumerate(private) if r["conflict"])]["hyp"] = "example"
        self.assertEqual(h.score(private, fake)["script"]["conflicts"]["disagreeing_pairs"], 1)

    def test_refuse_existing_source_and_worktree_destinations(self):
        with self.assertRaises(FileExistsError):
            h.stage(self.root, self.root)
        with self.assertRaises(ValueError):
            h.stage(self.root, self.root / "blind")
        (self.out.parent / ".git").mkdir()
        with self.assertRaises(ValueError):
            h.stage(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_corrupt_duplicate_structure_and_path_are_rejected(self):
        manifest = self.root / "notes_lines" / "manifest.jsonl"
        rows = list(map(json.loads, manifest.read_bytes().splitlines()))
        for change in (dict(ref=rows[0]["ref"]), dict(img="../elsewhere"), dict(page="extra"),
                       dict(gt_conf="unknown"), dict(id=rows[0]["id"])):
            altered = rows[:1] + [dict(rows[1], **change)] + rows[2:]
            manifest.write_text("\n".join(map(json.dumps, altered)))
            with self.assertRaisesRegex(ValueError, "^invalid private historical fixtures$"):
                h.prepare(self.root)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.private = [dict(id=f"{i:064x}", image_sha256=f"{10+i:064x}", page=i // 2,
                             round="r2", category="clean", confidence="high", conflict=False, ref=s)
                        for i, s in enumerate(("০০৭", "৯। নদী", "abcdefghij", "কলম"))]

    def readings(self, texts):
        return [dict(id=label["id"], hyp=s, truncated=False)
                for label, s in zip(self.private, texts, strict=True)]

    def test_legacy_and_script_preserving_conventions(self):
        self.assertEqual(h.hn_notes("▪ ০৯। ‘বাঁশ’—[ফুল] (১২) ।"), "বাঁশ - ফুল 12।")
        self.assertEqual(h.hn_notes("৩.১৪"), "14")
        rows = self.readings(["007", "নদী", "abcXXXXXXX", ""])
        rows[1]["truncated"] = True
        result = h.score(self.private, rows)
        script, legacy = (result[key]["all"] for key in ("script", "legacy"))
        self.assertEqual((script["digit_lines"], script["digit_count"]), (2, 4))
        self.assertEqual((script["digit_changes"], script["script_only"], script["digit_value_changes"]),
                         (2, 1, 1))
        self.assertEqual((legacy["exact"], legacy["digit_lines"], legacy["caps"]), (2, 1, 1))
        self.assertEqual((legacy["empty"], legacy["low_overlap"]), (1, 0))
        self.assertEqual(script["low_overlap"], 1)  # Digit scripts have no shared characters.
        more = self.readings(["7", "নদী", "abXXXXXXXX", "০১২"])
        counts = h.score(self.private, more)["script"]["all"]
        self.assertEqual((counts["digit_value_changes"], counts["invented_digits"]), (2, 1))
        self.assertEqual(counts["low_overlap"], 3)

    def test_legacy_normalized_blank_not_low_overlap(self):
        rows = self.readings(["(", "৭।", "", ""])
        legacy = h.score(self.private, rows)["legacy"]["all"]
        self.assertEqual((legacy["raw_empty"], legacy["empty"], legacy["low_overlap"]), (2, 4, 0))

    def test_paired_bootstrap_clusters_whole_pages(self):
        control = self.readings(["", "", "", ""])
        treatment = self.readings([r["ref"] for r in self.private])
        result = h.paired(self.private, control, treatment)
        for groups in result.values():
            r2 = groups["r2"]
            self.assertEqual((r2["exact_gained"], r2["exact_lost"], r2["empty_resolved"]), (4, 0, 4))
            self.assertEqual(r2["ger_delta_pp_95"], [-100.0, -100.0])
            self.assertEqual(r2["ger_delta_pp"], -100)
            self.assertNotIn("ger_delta_pp_95", groups["all"])
        # Two equally sized pages with opposing effects must resample to both endpoints.
        with patch.object(h, "DRAWS", 1000):
            self.assertEqual(h._interval({0: (-4, 10), 1: (4, 10)}), [-40., 40.])

    def test_unpaired_or_invalid_predictions_rejected(self):
        valid = self.readings([""] * 4)
        for wrong in [valid[:-1], valid[::-1], valid + valid[:1],
                      *[[dict(valid[0], **bad)] + valid[1:] for bad in
                        (dict(image_sha256="f" * 64), dict(img="wrong"), dict(hyp=None), dict(truncated=1))]]:
            with self.assertRaises(ValueError):
                h.score(self.private, wrong)
            with self.assertRaises(ValueError):
                h.paired(self.private, valid, wrong)


if __name__ == "__main__":
    unittest.main()
