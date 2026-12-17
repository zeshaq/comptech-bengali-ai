"""Invented overlap, order and integrity checks for the post hoc study 74 report."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

READY = all(find_spec(k) for k in ("cv2", "PIL", "numpy"))
if READY:
    from eval import hand_overlap74 as audit
    from eval.test_hand_metrics67 import box, outputs, records, reference


@unittest.skipUnless(READY, "Use benchmark image runtime")
class OverlapTests(unittest.TestCase):
    def fixture(self, labels, v5, learnt, texts):
        # Detection tuples are (vertical position, output slot). None marks an unsupported crop.
        targets, lines = [], []
        for i, text in enumerate(labels):
            targets.append((box(y=20*i), 0, None if text is None else len(lines), True))
            if text is not None:
                lines.append((0, True, text))

        def placed(rows):
            return [(box(y=20*i), slot) for i, slot in rows]

        page, layout = records(0, targets, placed(v5), placed(learnt))
        plan = audit.study.metrics.prepare([page], [layout])
        return plan, reference(*lines), outputs(*texts)

    def test_line_membership_and_conservation(self):
        plan, refs, readings = self.fixture(
            ["ক", "খ", "০", "১"], [(0,0), (1,1)], [(0,1), (2,2)], ["ক", "খ", "০"])
        report = audit.breakdown(plan, refs, readings)
        lines = report["lines"]
        self.assertEqual([b["n"] for b in lines.values()], [1]*4)
        self.assertEqual(lines["both"]["learnt"], dict(g_err=1, w_err=1, exact=0))
        self.assertEqual(lines["both"]["v5"]["exact"], 1)
        self.assertEqual(lines["v5_only"]["learnt"]["g_err"], 1)
        self.assertEqual(lines["learnt_only"]["learnt"]["exact"], 1)
        self.assertEqual(lines["neither"]["v5"], lines["neither"]["learnt"])
        self.assertEqual(report["pages"]["neither"]["n"], 1)
        original = audit.study.metrics.score(plan, refs, readings, [r.text for r in refs.lines])
        pinned = dict(geometry={}, breakdown={}, results={"prior": {"routes": {}}})
        for name, column in audit.COLUMNS.items():
            pinned["geometry"][name] = plan.geometry[column]
            pinned["breakdown"][name] = audit.study.layout_effect(plan, refs, readings, column)
            pinned["results"]["prior"]["routes"][name] = original["routes"][column]
        audit.reconcile(report, pinned)
        lines["both"]["learnt"]["w_err"] += 1
        with self.assertRaises(ValueError):
            audit.reconcile(report, pinned)
        lines["both"]["learnt"]["w_err"] -= 1
        # Preserve pooled scores but move a page into an incompatible geometry subset.
        pages = report["pages"]
        pages["neither"], pages["both"] = pages["both"], pages["neither"]
        with self.assertRaises(ValueError):
            audit.reconcile(report, pinned)
        with self.assertRaises(ValueError):
            audit.breakdown(plan, refs, {})

    def test_order_extras_and_duplicate_occurrences(self):
        correct = [(0,0), (1,1)]
        args = self.fixture(["ক", "খ"], correct[::-1], correct, ["ক", "খ"])
        result = audit.breakdown(*args)
        self.assertEqual(result["lines"]["both"]["v5"]["exact"], 2)
        self.assertEqual(result["pages"]["learnt_only"]["v5"]["w_err"], 2)
        args = self.fixture(["ক", "খ"], correct, correct+[(2,1)], ["ক", "খ"])
        row = audit.breakdown(*args)["pages"]["v5_only"]
        self.assertEqual(row["learnt"], dict(g_err=2, w_err=1, exact=0))
        self.assertEqual(row["v5"]["exact"], 1)

    def test_normalize_after_join(self):
        args = self.fixture(["ক", "।"], [(0,0), (1,1)], [(0,2), (1,3)], ["ক", "।", "ক।", ""])
        result = audit.breakdown(*args)
        self.assertEqual(result["lines"]["both"]["learnt"]["exact"], 0)
        self.assertEqual(result["pages"]["both"]["learnt"]["exact"], 1)
        self.assertEqual(result["pages"]["both"]["g_ref"], 2)

    def test_unsupported_and_missing_reference(self):
        # The quote normalizes to empty. A failure and a recognized empty string differ.
        args = self.fixture(['"'], [(0,None)], [(0,0)], [""])
        result = audit.breakdown(*args)
        self.assertEqual(result["lines"]["both"]["v5"]["exact"], 0)
        self.assertEqual(result["lines"]["both"]["learnt"]["exact"], 1)
        self.assertEqual(result["pages"]["both"]["v5"]["exact"], 1)
        args = self.fixture(["ক", None], [(0,0)], [], ["ক"])
        result = audit.breakdown(*args)
        self.assertEqual(result["lines"]["v5_only"]["n"], 1)
        self.assertEqual(sum(r["n"] for r in result["pages"].values()), 0)

    def test_binds_trace_and_emission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root/"fixture"
            (folder/"both").mkdir(parents=True)

            def store(path, value):
                path.write_bytes(audit.study.seal.encode(value))
                return audit.study.digest(path)

            traces = folder/"both/traces.jsonl"
            pin = store(traces, {"invented": True})
            evidence = {"n": 1}
            emission = store(folder/"emissions.lock", evidence)
            decoded = store(folder/"decoded.lock", dict(emissions=emission, evidence=evidence,
                            results={"both": dict(traces=pin, pin=emission)}))
            self.assertEqual(audit.traces(root, "fixture", decoded, emission), [{"invented": True}])
            with self.assertRaises(ValueError):
                audit.traces(root, "fixture", decoded, "0"*64)
            store(traces, {})
            with self.assertRaises(ValueError):
                audit.traces(root, "fixture", decoded, emission)
