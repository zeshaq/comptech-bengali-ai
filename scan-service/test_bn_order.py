"""Synthetic tests of the order control. No original crops or references."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
import bn_order as study


def fixture():
    dev = [dict(id="second", ref="cat"), dict(id="first", ref="dog")]
    grouped = {"page": {1: dev[1], 3: dev[0]}}
    truth = [dict(quad=[1], ref="dog"), dict(quad=[2]), dict(quad=[3], ref="cat")]
    routes = {k: [dict(id=k+"a", quad=[1]), dict(id=k+"b", quad=[3])] for k in ("jpeg", "source")}
    routes.update(v5=[dict(id=k) for k in ("a", "b", "c")], context=[dict(id=k) for k in ("d", "e", "f")])
    matches = dict(jpeg=[[0, 0], [1, 2]], source=[[0, 0], [1, 2]], v5=[[0, 0], [2, 2]], context=[[0, 0]])
    return [dict(writer="test", routes=routes, matches=matches, truth=truth)], dev, grouped


def row(key, value="cat", pad=20, tokens=3, capped=False):
    return dict(id=key, hyp=value.strip(), raw_hyp=value, prompt_tokens=20, pad=pad,
                tokens=tokens, truncated=capped)


def item():
    key = "a"*64
    return dict(id=key, img=key+".png", image_sha256=key, width=140, height=20)


class Order(unittest.TestCase):
    def test_manifest_order_and_hole(self):
        pages, dev, grouped = fixture()
        controls, pairs = study.identities(pages, dev, grouped)
        self.assertEqual([x[2:] for x in controls], [("jpegb", "sourceb"), ("jpega", "sourcea")])
        self.assertEqual([x[4] for x in pairs], ["retained", "unmatched", "lost"])
        self.assertIsNone(pairs[1][1])
        pages[0]["matches"]["source"][1][1] = 1
        with self.assertRaises(ValueError):
            study.identities(pages, dev, grouped)

    def test_geometry_drift(self):
        pages, dev, grouped = fixture()
        pages[0]["matches"]["context"][0][1] = 2
        with self.assertRaises(ValueError):
            study.identities(pages, dev, grouped)
        pages, dev, grouped = fixture()
        pages[0]["routes"]["context"][2]["id"] = "c"
        with self.assertRaises(ValueError):
            study.identities(pages, dev, grouped)

    def test_only_five_keys(self):
        files, lock = study.stage_files({"jpeg": [item()]})
        self.assertEqual(json.loads(files["jpeg/manifest.jsonl"]), item())
        self.assertEqual(lock["manifests"]["jpeg"]["n"], 1)
        for change in [dict(ref="cat"), dict(writer="x"), dict(img="../a"), dict(id="b")]:
            with self.assertRaises(ValueError):
                study.stage_files({"jpeg": [dict(item(), **change)]})

    def test_replay_uses_raw_tokens_and_width(self):
        labels = [("writer", "cat", "a", "b")]
        def read(key, **kwargs):
            r = row(key, **kwargs)
            return SimpleNamespace(rows=[r], widths=[r["pad"]])
        old, src, union = read("old"), read("b"), SimpleNamespace(rows=[row("b"), row("a")])
        def replay(**changes):
            return study.compare_controls(labels, old, union, read("a", **changes), src)
        self.assertTrue(replay()["jpeg_replay_exact"])
        for change in (dict(pad=21), dict(tokens=4), dict(value=" cat "), dict(capped=True)):
            self.assertFalse(replay(**change)["jpeg_replay_exact"])
        self.assertFalse(replay(pad=22)["both_aligned"])
        self.assertEqual(replay(capped=True)["archive_to_jpeg"]["delta"]["lost"], 1)

    def test_pair_scope_and_missing_reference(self):
        _, pairs = study.identities(*fixture())
        rows = [row(key, "dog" if key == "a" else "cat") for key in "abcdef"]
        old = SimpleNamespace(rows=[dict(r, pad=21) for r in rows])
        new = SimpleNamespace(rows=rows)
        out = study.compare_pairs(pairs, old, new)
        self.assertEqual(out["all"]["union_to_single_v5"]["changed"]["padded"], 3)
        self.assertEqual(out["anchored"]["single_v5_to_context"]["left"]["items"], 2)
        self.assertEqual(out["lost"]["single_v5_to_context"]["delta"]["edits"], 0)
        self.assertEqual(out["retained"]["single_v5_to_context"]["delta"]["edits"], 3)
        self.assertEqual(out["anchored"]["single_after_reassignment_delta"]["edits"], 6)
        self.assertEqual(set(out["unmatched"]["single_v5_to_context"]), {"changed"})
        new.rows[0]["prompt_tokens"] = 19
        with self.assertRaises(ValueError):
            study.compare_pairs(pairs, old, new)

    def test_runtime_rejects_wrong_size_or_padding(self):
        bench = study.bn.bench
        rec = item()
        timing = dict(n=1, tokens=3, padded_input_width=20, generate_seconds=.2, seconds=.3)
        meta = dict(timestamp="2026-12-17T00:00:00+00:00", script_sha256=study.digest(Path(bench.__file__).read_bytes()),
                    input_sha256=study.digest(json.dumps([rec], sort_keys=True).encode()),
                    repo=bench.MODELS["v1"].repo, revision=bench.MODELS["v1"].revision, seed=42,
                    gpu="NVIDIA L40S", gpu_uuid="test", torch="2.8.0+cu128", cuda="12.8", transformers="5.14.1",
                    dtype="torch.bfloat16", prompt="OCR:", text_attention="sdpa", vision_attention="sdpa",
                    mrope_section=[16, 24, 24], decode=bench.DECODE, batch_size=1, load_seconds=1.,
                    warmup=timing, empty=0, truncated=0, peak_allocated_mib=1, peak_reserved_mib=2,
                    **bench.summarize([timing]))
        pred = dict(row(rec["id"]), **rec, engine=meta["repo"], revision=meta["revision"])
        del pred["pad"]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for file, value in zip(study.FILES, (meta, pred, timing), strict=True):
                (folder / file).write_bytes(study.encode(value))
            self.assertEqual(study.inference(folder, [rec], 1).widths, [20])
            with self.assertRaises(ValueError):
                study.inference(folder, [rec], 8)
            (folder / "batches.jsonl").write_bytes(study.encode(dict(timing, padded_input_width=21)))
            with self.assertRaises(ValueError):
                study.inference(folder, [rec], 1)


if __name__ == "__main__":
    unittest.main()
