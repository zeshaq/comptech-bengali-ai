from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bps_integrity as bps


class Integrity(unittest.TestCase):
    def test_lookup_handles_decomposed_nukta(self):
        self.assertEqual(list(bps.classes(" ".join(bps.CH))), list(range(60)))
        self.assertEqual(list(bps.classes("ড়ঢ়য় ২৩")), [43, 44, 45, 51, 52])
        with self.assertRaises(ValueError):
            list(bps.classes("123"))

    def test_legacy_assembly_rejects_other_revisions_and_images(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "manifest.jsonl"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                bps.training_rows(path)
            folder = root / "lines"
            folder.mkdir()
            (folder / "bps_tr_00001.jpg").write_bytes(b"changed")
            row = dict(id="bps_tr_00001", img="lines/bps_tr_00001.jpg", ref="৯", writer="16")
            with patch.object(bps, "load_rendered"), patch.object(bps, "eligible_bps", return_value=[row]):
                with self.assertRaisesRegex(ValueError, "training images"):
                    bps.training_rows(path)
                row["img"] = "../other.jpg"
                with self.assertRaisesRegex(ValueError, "image path"):
                    bps.training_rows(path)

    def test_collision_keys_and_repeated_copies(self):
        pairs, stats = bps.collisions([(23, 35, b"a"), (23, 30, b"a"), (23, 35, b"a")])
        self.assertEqual(pairs, {(23, 30, 35)})
        self.assertEqual(stats["repeated_keys"], 1)
        for rows in ([(1, 1, b"a"), (2, 1, b"a")], [(1, 1, b"a"), (1, 1, b"b")],
                     [(1, 1, b"a"), (1, 2, b"a"), (1, 3, b"a")]):
            with self.assertRaises(ValueError):
                bps.collisions(rows)

    def test_sheet_filter_is_more_conservative_than_identical_keys(self):
        rows = [dict(id="a", writer="68", ref="২৩২"), dict(id="b", writer="68", ref="৭"),
                dict(id="c", writer="69", ref="২৩")]
        self.assertEqual([bps.affected(r) for r in rows], [3, 0, 0])
        with self.assertRaisesRegex(ValueError, "exclusions changed"):
            bps.exclusions(rows)
        with patch.object(bps, "check_ids", side_effect=lambda ids, count, digest: set(ids)) as checks:
            self.assertEqual(bps.eligible_bps(iter(rows)), [rows[2]])
            self.assertEqual(checks.call_args_list[0].args[0], ["a"])
            self.assertEqual(checks.call_args_list[1].args[0], ["a", "b"])
            self.assertEqual(bps.eligible_bps([dict(id="d", writer="71", ref="৫")]), [])
            with self.assertRaisesRegex(ValueError, "reserved"):
                bps.eligible_bps([dict(id="e", writer="70", ref="৫")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bps.exclusions(rows + rows)
        with self.assertRaisesRegex(ValueError, "sheet mismatch"):
            bps.affected(dict(rows[0], page="bps_7"))


if __name__ == "__main__":
    unittest.main()
