"""Tamper tests for joining the two aggregate scoring receipts. No model or image data."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import print_review81_study as runner


def example():
    proof = dict(hosts=["a"*64, "b"*64, "c"*64], program=runner.blind.PROGRAM, models="0"*64)
    seeds = runner.blind.lock.SEEDS
    baseline = dict(geometry={"placed": {"gold": 86016}}, readings={"pages": {"exact": 1, "both": 0}})
    predictions = {"varied": {seed: str(i)*64 for i, seed in enumerate(seeds)}}
    stats = dict(stage=runner.measures.study.PACK, sources=256, predictions=predictions)
    original = dict(geometry=baseline["geometry"], seeds={seeds[0]: baseline["readings"]})
    earlier = dict(stats, methods={"varied": original}, source_pin=proof["program"], lock=proof["models"],
                   host=dict(zip(seeds, proof["hosts"], strict=True)), sources_sha256=runner.blind.study.sources())
    return proof, json.loads(runner.dump(earlier)), dict(stats, baseline=baseline)


class Binding(unittest.TestCase):
    def test_full_count_match(self):
        proof, earlier, new = example()
        runner.cross_check(proof, earlier, new)
        for key, value in (("both", 1), ("exact", True), ("exact", 1.0), ("new", 0)):
            edited = deepcopy(new)
            edited["baseline"]["readings"]["pages"][key] = value
            with self.assertRaises(ValueError):
                runner.cross_check(proof, earlier, edited)
        new["baseline"]["geometry"]["placed"]["gold"] -= 1
        with self.assertRaises(ValueError):
            runner.cross_check(proof, earlier, new)

    def test_host_order_and_inputs(self):
        proof, earlier, new = example()
        for key in ("stage", "host", "sources", "source_pin", "sources_sha256", "predictions", "lock"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner.cross_check(proof, dict(earlier, **{key: None}), new)
        with self.assertRaises(ValueError):
            runner.cross_check(dict(proof, hosts=proof["hosts"][::-1]), earlier, new)
        new["predictions"]["varied"][1218] = "f"*64
        with self.assertRaises(ValueError):
            runner.cross_check(proof, earlier, new)

    def test_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"report.json"
            path.write_bytes(runner.dump({"n": 1}))
            pin = runner.digest(path)
            self.assertEqual(runner.evidence(path, pin), {"n": 1})
            alias = path.with_suffix(".link")
            alias.symlink_to(path)
            with self.assertRaises(ValueError):
                runner.evidence(alias, pin)
            path.write_bytes(b'{"n": 0, "n": 1}\n')
            for check in (pin, runner.digest(path)):
                with self.assertRaises(ValueError):
                    runner.evidence(path, check)

    def test_early_failure_before_opening_scored_data(self):
        with tempfile.TemporaryDirectory() as folder:
            lab = Path(folder)
            (lab/"spacing78").mkdir(mode=0o700)
            source = sha256(runner.dump(runner.sources())).hexdigest()
            with patch.object(runner, "evidence") as read, patch.object(runner.blind, "verified") as replay:
                with self.assertRaises(ValueError):
                    runner.score(lab, "x", "y", "0"*64)
                replay.assert_not_called()
                replay.side_effect = ValueError("replay failed")
                with self.assertRaisesRegex(ValueError, "replay failed"):
                    runner.score(lab, "x", "y", source)
                read.assert_not_called()
