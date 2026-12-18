"""Verify the exchange plan, physical positions, and orientation independently of line choices."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import line_guard_b_set as panel
import line_guard_study as study


def latent(ref, text):
    """Walk mirror and partner edges, starting at the shop header, without a layout key."""
    edges = {i:{9-i} for i in range(1, 9)}
    remaining = set(edges)
    for pair in ref["candidates"].values():
        i, j = [p["line"] for p in pair]
        edges[i].add(j)
        edges[j].add(i)
        remaining.difference_update([i, j])
    lines = text.splitlines()
    heading, = (k for k in remaining if lines[k-1] not in sum(panel.prior.NOTES, ()))
    tags, stack = {heading:0}, [heading]
    while stack:
        i = stack.pop()
        for j in edges[i]:
            if j not in tags:
                stack.append(j)
            if tags.setdefault(j, 1-tags[i]) != 1-tags[i]:
                raise ValueError("Orientation conflict")
    if tags.keys() != edges.keys():
        raise ValueError("Disconnected layout")
    return tags


class GuardPosition(TestCase):
    def test_orientation(self):
        for rows, expected in ((panel.prior.build(), [112, 8]), (panel.build(), [60, 60])):
            observed, locations = Counter(), Counter()
            for page, ref in rows:
                tags = latent(ref, page["text"])
                for field, k in ref["answers"].items():
                    if k is not None:
                        observed[field, tags[k]] += 1
                        locations[field, k] += 1
            for field in panel.FIELDS:
                self.assertEqual([observed[field, i] for i in range(2)], expected)
                self.assertEqual([locations[field, i] for i in range(1, 9)], [15]*8)

    def test_only_reorder(self):
        def index(rows):
            return {(r["group"], r["state"], r["order"]):(p["text"], r["reasons"]) for p, r in rows}
        a, b = index(panel.prior.build()), index(panel.build())
        self.assertEqual(a.keys(), b.keys())
        self.assertEqual(sum(a[k] != b[k] for k in a), 212)
        for k, (text, reasons) in a.items():
            self.assertEqual(reasons, b[k][1])
            self.assertCountEqual(text.splitlines(), b[k][0].splitlines())
        with self.assertRaises(ValueError):
            panel.audit(panel.prior.build())
        with mock.patch.object(panel, "SWAPS", "0"*60), self.assertRaises(ValueError):
            panel.build()

    def test_fresh_receipt(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)/"stage"
            self.assertEqual(panel.prepare(dest), study.DATA)
            self.assertEqual(panel.prepare(dest, verify=True), study.DATA)
            out = dest/"inputs"/"pages.jsonl"
            with out.open("ab") as handle:
                handle.write(b"\n")
            with self.assertRaises(ValueError):
                panel.prepare(dest, verify=True)
