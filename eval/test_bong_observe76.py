"""Synthetic observer and decoding receipts, with no model, GPU or original inputs."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

try:
    import numpy as np
    if __package__:
        from . import bong_observe76 as b
    else:
        import bong_observe76 as b
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "regex"}:
        raise
    b = None


def put(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def save(path, a):
    np.save(path, a, allow_pickle=False)
    path.chmod(0o600)
    return sha256(path.read_bytes()).hexdigest()


def compact(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"))+"\n").encode()


def pin(key):
    return sha256(key.encode()).hexdigest()


@unittest.skipUnless(b, "Requires NumPy and regex")
class Observer(unittest.TestCase):
    def setUp(self):
        self.lab = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.lab/"bong76"
        self.images, self.emissions = self.root/"inputs", self.root/"emissions"
        for folder in (self.root, self.images, self.emissions):
            folder.mkdir(mode=0o700)
        put(self.root/"local.json", b"outside blind inputs")
        self.sizes = {512:2, 1280:1, 1536:1}

    def _stage(self):
        buckets = []
        for w, n in self.sizes.items():
            a = np.full((n,48,w), 255, np.uint8)
            a[:,7,8] = np.arange(n)
            a = np.stack(sorted(a, key=lambda x:sha256(x).digest()))
            digest = save(self.images/f"images_{w}.npy", a)
            buckets.append(dict(width=w, n=n, sha256=digest))
        self.doc = dict(version="hand-rows74-blind-v1", buckets=buckets, n=sum(self.sizes.values()))
        self.pin = put(self.images/"hashes.json", compact(self.doc))

    def test_private_derivation(self):
        frozen = b.base.study.CODE/"emit_rows74.py"
        source = frozen.read_bytes()
        target = self.lab/"emit_rows76.py"
        self.assertEqual(b.observer(target), "577f0f5e0f0d8e674d093ea190c605f2653766daf2760f62fa1ec23008fca730")
        self.assertEqual(target.read_bytes(), source.replace(b"MAX_ROWS = 2500\n", b"MAX_ROWS = 5000\n", 1))
        self.assertEqual(frozen.read_bytes(), source)
        self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            b.observer(target)
        with self.assertRaises(ValueError):
            b.observer(self.lab/"emit_rows74.py")
        (self.root/".git").mkdir()
        with self.assertRaises(ValueError):
            b.observer(self.root/"emit_rows76.py")

    def test_dynamic_limit_and_receipt(self):
        self._stage()
        for n in (1, 2500, 2501, 5000):
            doc = dict(self.doc, n=n, buckets=[dict(width=1536, n=n, sha256=pin("array"))])
            self.assertEqual(b._sizes(compact(doc))[0], {1536:n})
        for n in (0, 5001, True, 2.0):
            doc = dict(self.doc, n=n, buckets=[dict(width=1536, n=n, sha256=pin("array"))])
            with self.assertRaises(ValueError):
                b._sizes(compact(doc))
        good = [dict(width=w, n=1000, sha256=pin(str(w))) for w in (512, 768, 1024, 1280, 1536)]
        doc = dict(self.doc, n=5000, buckets=good)
        self.assertEqual(tuple(b._sizes(compact(doc))[0]), b.WIDTHS)
        bad = [dict(doc, buckets=rows) for rows in ([], good[::-1], [good[0]]*5)]
        for change in (dict(width=512.), dict(width=384), dict(n=True), dict(page=1), dict(sha256="x")):
            bad.append(dict(doc, buckets=[dict(good[0], **change), *good[1:]]))
        for invalid in [*bad, dict(doc, n=4999), dict(doc, role="extra"), dict(doc, version="other")]:
            with self.assertRaises(ValueError):
                b._sizes(compact(invalid))
        for invalid in (compact(doc)[:-1], b'{"n":5000,'+compact(doc)[1:], b.seal.encode(doc)):
            with self.assertRaises(ValueError):
                b._sizes(invalid)

    def test_invented_rasters_and_permissions(self):
        self._stage()
        self.assertEqual(b.counts(self.lab, self.pin), self.sizes)
        with self.assertRaises(ValueError):
            b.counts(self.lab, pin("another"))
        path = self.images/"images_512.npy"
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            b.counts(self.lab, self.pin)
        path.chmod(0o600)
        a = np.load(path, allow_pickle=False)
        margin = a.copy()
        margin[0,7,-8] = 0
        for altered in (margin, a[::-1], a[[1,1]], a.astype(np.int8), a[:,:,:-1]):
            self.doc["buckets"][0]["sha256"] = save(path, altered)
            token = put(self.images/"hashes.json", compact(self.doc))
            with self.assertRaises(ValueError):
                b.counts(self.lab, token)
        path.rename(self.root/"hidden.npy")
        path.symlink_to(self.root/"hidden.npy")
        with self.assertRaises(ValueError):
            b.counts(self.lab, token)

    def _host(self, tag, info):
        folder = self.emissions/tag
        files = ["predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in self.sizes)]
        info["files"] = {name:b.digest(folder/name) for name in files}
        put(folder/"summary.json", b.seal.encode(info))
        raw = "".join(f"{b.digest(folder/name)}  {name}\n" for name in ["summary.json", *files])
        put(self.emissions/(tag+".hashes"), raw.encode())

    def test_no_outputs_on_untrusted_observations(self):
        self._observations()
        self.assertEqual(b.counts(self.lab, self.pin), self.sizes)
        # A syntactically correct receipt cannot substitute for the original fit records.
        self._runs()
        self.assertTrue(all(b.digest(Path(m.__file__)) == h
                            for m,h in {**b.base.SOURCES, **b.base.previous.SCRIPTS}.items()))
        with self.assertRaises(ValueError):
            b.freeze(self.lab, self.pin)
        self.assertFalse((self.root/"emissions.lock").exists())
        with self.assertRaises(ValueError):
            b.decode(self.lab, self.pin, pin("missing"))
        with self.assertRaises(ValueError):
            b.reviewed(self.lab, self.pin, pin("missing"))
        self.assertFalse((self.root/"both").exists())
        self.assertFalse((self.root/"decoded.lock").exists())

    def _observations(self):
        self._stage()
        self.zero = datetime(2025,1,1,tzinfo=timezone.utc)
        self.lock = dict(inputs=b.seal.BLIND, loader=b.seal.LOADER, emitter=b.seal.EMITTER,
                         observer=b.seal.OBSERVER, env=dict(device="synthetic"),
                         models={t:{k:pin(t+k) for k in ("config","training","weights")} for t in b.TAGS})
        for j, tag in enumerate(b.TAGS):
            folder = self.emissions/tag
            folder.mkdir(mode=0o700)
            pred, paths = [], []
            for w, n in self.sizes.items():
                a = np.zeros((n,w//4,165), np.float32)
                a[:,:,0] = 30.
                a[:,[0,1,3],162] = 80.
                a[:,-1,164] = 80.
                for i in range(n):
                    token = 5+i+j
                    a[i,8,token] = 80.
                    paths.append(dict(bucket=w, slot=i, path=a[i].argmax(-1).tolist(), malformed=3))
                    pred.append(dict(bucket=w, slot=i, ids=[131,131,token,137]))
                save(folder/f"logits_{w}.npy", a)
            put(folder/"paths.jsonl", b.base.replay.serialize(paths))
            put(folder/"predictions.jsonl", b.base.replay.serialize(pred))
            info = dict(tag=tag, env=self.lock["env"], lock=b.LOCK, inputs=self.pin, source=b.OBSERVER,
                        previous_inputs=self.lock["inputs"], previous_observer=self.lock["observer"],
                        pins=self.lock["models"][tag], loader=self.lock["loader"], emitter=self.lock["emitter"],
                        seed=1217+j, arm="logical", condition="both", dtype="float32", tf32=False, batch=32,
                        n=len(paths), start=(self.zero+timedelta(seconds=2*j+1)).isoformat(),
                        batches=[dict(width=w,n=min(32,n-i),seconds=.02,copy_seconds=.001)
                                 for w,n in self.sizes.items() for i in range(0,n,32)],
                        peak_allocated=1024, peak_reserved=2048, malformed=3*len(paths),
                        load_seconds=.2, prep_seconds=.01, warmup_seconds=.1)
            self._host(tag, info)

    def _runs(self):
        return b._runs(self.emissions, self.pin, self.sizes, self.lock, self.zero)

    def test_tags_replay_seals_and_chronology(self):
        self.sizes = {768:33, 1024:1}
        self._observations()
        runs, tables = self._runs()
        self.assertEqual(tuple(runs), ("both-1217", "both-1218", "both-1219"))
        self.assertEqual([x.shape for x in b.base._blocks(tables, self.sizes)],
                         [(32,3,192,165), (1,3,192,165), (1,3,256,165)])
        tag = b.TAGS[1]
        good = json.loads((self.emissions/tag/"summary.json").read_bytes())
        overlap = (self.zero+timedelta(seconds=1.25)).isoformat()
        wrong = deepcopy(good["batches"])
        wrong[1]["n"] = 32
        for change in (dict(source=b.base.OBSERVER), dict(inputs=pin("other")), dict(arm="reordered"),
                       dict(pins=self.lock["models"][b.TAGS[2]]), dict(note="extra"), dict(start=overlap),
                       dict(malformed=True), dict(seed=1217), dict(tf32=0), dict(batches=wrong)):
            self._host(tag, dict(good, **change))
            with self.assertRaises(ValueError):
                self._runs()
        self._host(tag, good)
        path = self.emissions/(tag+".hashes")
        put(path, path.read_bytes().rstrip())
        with self.assertRaises(ValueError):
            self._runs()

    def test_rehashed_semantic_changes(self):
        self._observations()
        tag = b.TAGS[0]
        folder = self.emissions/tag
        info = json.loads((folder/"summary.json").read_bytes())
        for name, key, value in (("paths.jsonl","path",131), ("predictions.jsonl","ids",7)):
            path = folder/name
            good = path.read_bytes()
            rows = [json.loads(x) for x in good.splitlines()]
            rows[0][key][0] = value
            put(path, b.base.replay.serialize(rows))
            self._host(tag, info)
            with self.assertRaises(ValueError):
                self._runs()
            put(path, good)
        path = folder/"logits_1536.npy"
        a = np.load(path, allow_pickle=False)
        a[0,12,8] = -np.inf
        save(path, a)
        self._host(tag, info)
        with self.assertRaises(ValueError):
            self._runs()

    def test_synthetic_reference_and_trace_evidence(self):
        self._observations()
        runs, tables = self._runs()
        lm = b.base.beam.CharacterLM([bytes([131,131,5,137]), bytes([8,6,3,7])])
        for bad in (0, True, 9):
            with self.assertRaises(ValueError):
                b._reference(tables, self.sizes, lm, bad)
        rows = b._reference(tables, self.sizes, lm, 2)
        self.assertEqual([(x["bucket"], x["slot"]) for x in rows], [(512,0),(512,1),(1280,0),(1536,0)])
        for row in rows:
            self.assertEqual(set(row["raw"]), set(b.base.replay.KEYS))
            self.assertEqual(row["raw"]["logical-1217"], [162,162,5+row["slot"],164])
        folder = self.root/"both"
        folder.mkdir(mode=0o700)
        trace = put(folder/"traces.jsonl", b.base.replay.serialize(rows))
        evidence = pin("emissions")
        info = dict(pin=evidence, arm="both", traces=trace, checks=b.base._checks(self.sizes, 2, .1),
                    n=len(rows), python=sys.version.split()[0], numpy=np.__version__)
        checksum = put(folder/"summary.json", b.seal.encode(info))
        record, checked = b._readback(folder, evidence, self.sizes, runs)
        self.assertEqual(record["summary"], checksum)
        self.assertEqual(record["checks"]["all_twelve"], 2)
        self.assertEqual(record["checks"]["ensemble"], 4)
        self.assertEqual(checked, rows)
        with self.assertRaises(ValueError):
            b._readback(folder, pin("other"), self.sizes, runs)
        rows[0]["raw"]["logical-1218"][-1] = 4
        info["traces"] = put(folder/"traces.jsonl", b.base.replay.serialize(rows))
        put(folder/"summary.json", b.seal.encode(info))
        with self.assertRaises(ValueError):
            b._readback(folder, evidence, self.sizes, runs)


if __name__ == "__main__":
    unittest.main()
