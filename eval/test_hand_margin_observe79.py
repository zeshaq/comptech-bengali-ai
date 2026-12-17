"""Invented CPU-only #79 receipts, rasters and emissions. No model or dataset."""
from datetime import timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

try:
    import numpy as np
    if __package__:
        from . import hand_margin_observe79 as m, test_bong_observe76 as synthetic
    else:
        import hand_margin_observe79 as m
        import test_bong_observe76 as synthetic
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "regex"}:
        raise
    m = None


@unittest.skipUnless(m, "Requires NumPy and regex")
class Margins(unittest.TestCase):
    def setUp(self):
        self.lab = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.lab/"margin79"
        self.images, self.out = self.root/"inputs", self.root/"emissions"
        for folder in (self.root, self.images, self.out):
            folder.mkdir(mode=0o700)
        for owner, name in ((m.base, "_history"), (m.base, "_prior"), (m.base.previous, "input_lock"),
                            (m.base.beam, "fit_lm"), (m.base.beam, "_training_rows")):
            self.enterContext(patch.object(owner, name, side_effect=AssertionError("Unexpected historical read")))

    def test_private_observer_and_sources(self):
        src = m.seal.CODE/"emit_rows74.py"
        before = src.read_bytes()
        out = self.lab/"emit_rows79.py"
        self.assertEqual(m.observer(out), "bad33a63e042dbe0d577254711ab5e6e1a18cd16571ceef057a30c1ea28de7da")
        self.assertEqual(out.read_bytes(), before.replace(b"MAX_ROWS = 2500\n", b"MAX_ROWS = 6000\n", 1))
        self.assertEqual(src.read_bytes(), before)
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        (self.root/".git").mkdir()
        for bad in (out, self.root/out.name, self.lab/"emit_rows76.py"):
            with self.assertRaises(ValueError):
                m.observer(bad)
        for key in ("PRIOR_LOADER", "DECODER77", "VERIFIER76", "MAX_ROWS"):
            with patch.object(m, key, 5000), self.assertRaises(ValueError):
                m.observer_bytes()

    def test_schema_limits_and_exact_roster(self):
        self.assertEqual(m.INPUTS, "4e7d2c938e2df5e618b351b76a2656dccd2d0df1155ef8422bb06dd0670e7dd6")
        self.assertEqual(list(m.COUNTS.items()), [(512,1833),(768,2956),(1024,696),(1280,78)])
        self.assertEqual(sum(m.COUNTS.values()), 5563)
        self.assertEqual(sum((n+31)//32 for n in m.COUNTS.values()), 176)
        rows = [dict(width=w, n=n, sha256=synthetic.pin(str(w))) for w,n in m.COUNTS.items()]
        doc = dict(version="hand-rows74-blind-v1", n=5563, buckets=rows)
        self.assertEqual(m._sizes(synthetic.compact(doc)), (m.COUNTS, rows))
        maximum = dict(doc, n=6000, buckets=[dict(rows[0], n=6000)])
        self.assertEqual(m._sizes(synthetic.compact(maximum))[0], {512:6000})
        for bad in (dict(doc, n=5564), dict(doc, buckets=rows[::-1]), dict(doc, page=2),
                    dict(doc, buckets=[dict(rows[0], width=768), *rows[1:]]),
                    dict(doc, buckets=[dict(rows[0], width=512.0), *rows[1:]]),
                    dict(doc, n=6001, buckets=[dict(rows[0], n=6001)])):
            with self.assertRaises(ValueError):
                m._sizes(synthetic.compact(bad))
        for bad in (m.seal.encode(doc), b'{"n":5563,'+synthetic.compact(doc)[1:]):
            with self.assertRaises(ValueError):
                m._sizes(bad)

    def _fixtures(self, counts=None):
        # Reuse only the invented #76 arrays and paths. Rebind the new observer
        # and create a miniature history consisting entirely of receipts.
        case = synthetic.Observer()
        case.images, case.emissions = self.images, self.out
        case.sizes = counts or {512:2, 1280:1}
        case._observations()
        self.case = case
        self.pin = case.pin
        self.enterContext(patch.object(m, "INPUTS", self.pin))
        self.enterContext(patch.object(m, "COUNTS", case.sizes))
        self.history = self.lab/"variation61"
        self.history.mkdir(mode=0o700)
        scripts = ("fit_line.py", "fit_variation.py", "line_crnn.py", "order.py", "writer_variation.py")
        lock = dict(case.lock, version=m.seal.VERSION, schedule=list(m.seal.TAGS),
                    scripts={k:m.digest(m.seal.CODE/k) for k in scripts},
                    models={tag:{k:synthetic.pin(tag+k) for k in m.seal.FILES} for tag in m.seal.TAGS})
        pin = m.save(self.history/"models.lock", m.seal.encode(lock))
        self.enterContext(patch.object(m, "LOCK", pin))
        observations = {}
        for i, tag in enumerate(m.seal.TAGS):
            folder = self.history/"emissions"/tag
            folder.mkdir(mode=0o700, parents=True)
            info = dict(tag=tag, lock=pin, source=m.seal.OBSERVER, inputs=m.seal.BLIND, pins=lock["models"][tag],
                        start=(case.zero-timedelta(seconds=100-i)).isoformat(), env=case.lock["env"],
                        files={"predictions.jsonl":synthetic.pin(tag)}, peak_allocated=1, peak_reserved=2,
                        malformed=0, prep_seconds=.01, load_seconds=.01, warmup_seconds=.01,
                        batches=[dict(width=w, n=min(32,n-j), seconds=.002, copy_seconds=.001)
                                 for w,n in m.base.pilot.BUCKETS.items() for j in range(0,n,32)])
            summary = m.save(folder/"summary.json", m.seal.encode(info))
            observations[tag] = dict(summary=summary, times=m.base.previous.batch_times(info), files=info["files"])
        archive = dict(lock=pin, source=m.base.SOURCES[m.base.previous], observations=observations,
                       decoder=m.base.replay.DECODER, prior=m.base.previous.PRIOR)
        self.enterContext(patch.object(m.base, "ARCHIVE", m.save(self.history/"emissions.lock",m.seal.encode(archive))))
        for tag in m.TAGS:
            info = json.loads((self.out/tag/"summary.json").read_bytes())
            case._host(tag, dict(info, source=m.OBSERVER, lock=pin))

    def test_history_allows_only_receipts(self):
        self._fixtures()
        files = {self.history/p for p in ("models.lock","emissions.lock")}
        files.update(self.history/"emissions"/t/"summary.json" for t in m.seal.TAGS)
        opened, original = [], Path.open

        def limited(path, *args, **kwargs):
            if path.is_relative_to(self.lab):
                self.assertIn(path, files)
                opened.append(path)
            return original(path, *args, **kwargs)
        with patch.object(Path, "open", limited):
            m._history(self.lab)
        self.assertCountEqual(opened, files)
        path = self.history/"emissions"/m.seal.TAGS[-1]/"summary.json"
        data = path.read_bytes()
        path.write_bytes(data+b" ")
        with self.assertRaises(ValueError):
            m.freeze(self.lab, self.pin)
        path.rename(self.lab/"copy")
        (self.lab/"copy").write_bytes(data)
        path.symlink_to(self.lab/"copy")
        with self.assertRaises(ValueError):
            m._history(self.lab)
        self.assertFalse((self.root/"emissions.lock").exists())

    def test_raster_roster_and_inventory(self):
        self._fixtures()
        self.assertEqual(m.counts(self.lab, self.pin), self.case.sizes)
        with self.assertRaises(ValueError):
            m.counts(self.lab, synthetic.pin("unknown"))
        with patch.object(m, "COUNTS", {512:3}), self.assertRaises(ValueError):
            m.counts(self.lab, self.pin)
        (self.images/"unexpected").touch()
        with self.assertRaises(ValueError):
            m.counts(self.lab, self.pin)
        (self.images/"unexpected").unlink()
        path = self.images/"images_512.npy"
        a = np.load(path, allow_pickle=False)
        margin = a.copy()
        margin[:,0,7] = 0
        for bad in (a[::-1], a[[0,0]], margin):
            self.case.doc["buckets"][0]["sha256"] = synthetic.save(path, bad)
            pin = synthetic.put(self.images/"hashes.json", synthetic.compact(self.case.doc))
            with patch.object(m, "INPUTS", pin), self.assertRaises(ValueError):
                m.counts(self.lab, pin)

    def test_current_observation_order_and_costs(self):
        self._fixtures({768:33, 1024:1})
        data = m.inventory(self.lab, self.pin)
        self.assertEqual(data["schedule"], ["both-1217","both-1218","both-1219"])
        self.assertEqual(data["prior_loader"], m.PRIOR_LOADER)
        self.assertEqual(data["decoder77"], m.DECODER77)
        self.assertEqual(data["verifier76"], m.VERIFIER76)
        tag = m.TAGS[1]
        info = json.loads((self.out/tag/"summary.json").read_bytes())
        for wrong in (dict(source=m.previous.OBSERVER), dict(condition="original"), dict(seed=1217),
                      dict(malformed=True), dict(peak_reserved=1023), dict(tf32=0),
                      dict(start=(self.case.zero+timedelta(seconds=1.2)).isoformat()),
                      dict(batches=info["batches"][::-1]), dict(batches=info["batches"][:-1])):
            self.case._host(tag, dict(info, **wrong))
            with self.assertRaises(ValueError):
                m.inventory(self.lab, self.pin)
        self.case._host(tag, info)
        (self.out/"original-1217").mkdir()
        with self.assertRaises(ValueError):
            m.inventory(self.lab, self.pin)
        (self.out/"original-1217").rmdir()
        host = self.out/(tag+".hashes")
        host.write_bytes(host.read_bytes().rstrip())
        with self.assertRaises(ValueError):
            m.freeze(self.lab, self.pin)
        host.unlink()
        with self.assertRaises(ValueError):
            m.freeze(self.lab, self.pin)

    def test_rehashed_bad_frames_and_greedy(self):
        self._fixtures()
        tag = m.TAGS[0]
        folder = self.out/tag
        info = json.loads((folder/"summary.json").read_bytes())
        for key, name in (("ids","predictions.jsonl"), ("path","paths.jsonl")):
            raw = (folder/name).read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            rows[0][key][0] = 1
            synthetic.put(folder/name, m.base.replay.serialize(rows))
            self.case._host(tag, info)
            with self.assertRaises(ValueError):
                m.inventory(self.lab, self.pin)
            synthetic.put(folder/name, raw)
        path = folder/"logits_512.npy"
        frames = np.load(path, allow_pickle=False)
        frames[1,0,0] = -np.inf
        synthetic.save(path, frames)
        self.case._host(tag, info)
        with self.assertRaises(ValueError):
            m.freeze(self.lab, self.pin)

    def _weights(self):
        # Exercise the real numeric loader with an invented immutable table.
        self.enterContext(patch.dict(os.environ, {k+"_NUM_THREADS":"1" for k in ("OMP","MKL","OPENBLAS")}))
        lm = m.base.beam.CharacterLM([bytes([131,131,5,137]), bytes([8,6,3,7])])
        table = m.base.ensemble.Prior(lm)
        folder = self.lab/"prior80"
        folder.mkdir(mode=0o700)
        path = folder/"weights.bin"
        digest = m.save(path, table.keys.tobytes()+table.terms.tobytes())
        self.assertEqual(digest, table.hash)
        for mod, key, value in ((m.weights80, "LIMIT", len(table.keys)), (m.weights80.old, "PRIOR", digest),
                                (m.weights80.old, "BOUNDS", table.bounds_sha256),
                                (m.base.previous, "PRIOR", digest), (m.base, "BOUNDS", table.bounds_sha256)):
            self.enterContext(patch.object(mod, key, value))
        return path

    def test_weights_are_exclusive_and_guarded(self):
        path = self._weights()
        with patch.object(m.weights80, "load", wraps=m.weights80.load) as load:
            lm, portable, bounded = m._prior(self.lab)
            load.assert_called_once_with(path, audit=True)
        self.assertEqual(portable.fingerprint(), bounded.fingerprint())
        self.assertEqual(lm.classes, 165)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            m._prior(self.lab)
        path.chmod(0o600)
        path.write_bytes(path.read_bytes()[::-1])
        with self.assertRaises(ValueError):
            m._prior(self.lab)
        path.unlink()
        with self.assertRaises(ValueError):
            m._prior(self.lab)

    def test_cpu_freeze_decode_and_review(self):
        if any(not Path(k).exists() or m.base.native.digest(k) != v for k,v in m.base.native.TOOLCHAIN.items()):
            self.skipTest("Native replay needs the pinned CPU toolchain")
        path = self._weights()
        self._fixtures()
        pin = m.freeze(self.lab, self.pin)
        with self.assertRaises(ValueError):
            m.decode(self.lab, self.pin, synthetic.pin("wrong lock"))
        with self.assertRaises(ValueError):
            m.decode(self.lab, self.pin, pin, True)
        with patch.object(m.weights80, "load", wraps=m.weights80.load) as load:
            digest = m.decode(self.lab, self.pin, pin, 2)
            proof = m.reviewed(self.lab, self.pin, pin)
            self.assertEqual(load.call_args_list, [call(path, audit=True)]*2)
        record = proof["results"]["both"]
        self.assertEqual(record["summary"], digest)
        self.assertEqual(record["checks"]["all_twelve"], 2)
        self.assertEqual(record["checks"]["ensemble"], 3)
        folder = self.root/"both"
        _, rows = m._readback(folder, pin, self.case.sizes, proof["evidence"]["runs"])
        self.assertEqual(rows[0]["raw"]["logical-1217"], [162,162,5,164])
        self.assertTrue(all(len(row["raw"]) == 12 for row in rows))
        with self.assertRaises(ValueError):
            m.decode(self.lab, self.pin, pin)
        # A rehashed change that leaves the logical prediction byte-exact.
        # The full raw decoder replay must still reject the altered marker.
        rows[0]["raw"]["logical-1217"][0] = 131
        info = json.loads((folder/"summary.json").read_bytes())
        info["traces"] = synthetic.put(folder/"traces.jsonl", m.base.replay.serialize(rows))
        synthetic.put(folder/"summary.json", m.seal.encode(info))
        m._readback(folder, pin, self.case.sizes, proof["evidence"]["runs"])
        with self.assertRaisesRegex(ValueError, "Twelve-path disagreement"):
            m.reviewed(self.lab, self.pin, pin)


if __name__ == "__main__":
    unittest.main()
