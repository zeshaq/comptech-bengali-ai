"""Invented sealed receipts and scores only. No image, model or GPU dependencies."""
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
    if __package__:
        from . import hand_observe74 as h
    else:
        import hand_observe74 as h
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "regex"}:
        raise
    h = None


def put(path, payload):
    path.write_bytes(payload)
    path.chmod(0o600)
    return sha256(payload).hexdigest()


def npy(path, a):
    np.save(path, a, allow_pickle=False)
    path.chmod(0o600)
    return h.digest(path)


def digest(key):
    return sha256(key.encode()).hexdigest()


def compact(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"))+"\n").encode()


def batches(sizes):
    return [dict(width=w, n=min(32,n-i), seconds=.02, copy_seconds=.001)
            for w,n in sizes.items() for i in range(0,n,32)]


@unittest.skipUnless(h, "Requires NumPy and regex")
class Review(unittest.TestCase):
    def setUp(self):
        self.lab = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.lab/"page74"
        self.inputs = self.root/"inputs"
        self.emissions = self.root/"emissions"
        for path in (self.root, self.inputs, self.emissions):
            path.mkdir(mode=0o700)
        put(self.root/"links.json", b"not an input")
        self.sizes = {512: 2, 1536: 1}
        buckets = []
        for w, n in self.sizes.items():
            raster = np.full((n,48,w), 255, np.uint8)
            raster[:,3,9] = np.arange(n)
            images = np.stack(sorted(raster, key=lambda x: sha256(x).digest()))
            token = npy(self.inputs/f"images_{w}.npy", images)
            buckets.append(dict(width=w, n=n, sha256=token))
        self.doc = dict(version="hand-rows74-blind-v1", n=sum(self.sizes.values()), buckets=buckets)
        self.pin = put(self.inputs/"hashes.json", compact(self.doc))
        self.zero = datetime(2025, 1, 1, tzinfo=timezone.utc)
        self.lock = dict(inputs=h.seal.BLIND, loader=h.seal.LOADER, emitter=h.seal.EMITTER,
                         observer=h.seal.OBSERVER, env=dict(device="synthetic"),
                         models={t:{k:digest(t+k) for k in ("config","training","weights")} for t in h.seal.TAGS})
        self.enterContext(patch.object(h.previous, "input_lock", return_value=self.lock))
        self._history()
        for index, tag in enumerate(h.TAGS):
            self._run(index, tag)

    def _history(self):
        root = self.lab/"variation61"
        (root/h.seal.TAGS[-1]).mkdir(parents=True)
        training = dict(start=self.zero.isoformat(), elapsed=2., prepared_seconds=1.)
        self.lock["models"][h.seal.TAGS[-1]]["training"] = put(
            root/h.seal.TAGS[-1]/"training.json", h.seal.encode(training))
        records = {}
        for i, tag in enumerate(h.seal.TAGS):
            folder = root/"emissions"/tag
            folder.mkdir(parents=True)
            meta = dict(tag=tag, source=self.lock["observer"], pins=self.lock["models"][tag],
                        start=(self.zero+timedelta(seconds=2*i+2)).isoformat(), peak_allocated=16,
                        peak_reserved=32, malformed=0, prep_seconds=.01, load_seconds=.02,
                        warmup_seconds=.1, batches=batches(h.pilot.BUCKETS))
            records[tag] = dict(summary=put(folder/"summary.json", h.seal.encode(meta)),
                                times=h.previous.batch_times(meta))
        archived = dict(observations=records, lock=h.LOCK, prior=h.previous.PRIOR, source=h.SOURCES[h.previous])
        self.enterContext(patch.object(h, "ARCHIVE", put(root/"emissions.lock", h.seal.encode(archived))))

    def _run(self, index, tag):
        folder = self.emissions/tag
        folder.mkdir(mode=0o700)
        paths, outputs = [], []
        for w,n in self.sizes.items():
            a = np.zeros((n, w//4, 165), np.float32)
            a[:, :, 0] = 30.
            a[:, :2, 162] = 80.
            a[:, 3, 162] = 80.
            a[:, -1, 164] = 80.
            for i in range(n):
                symbol = 5+i+index
                a[i, 8, symbol] = 80.
                paths.append(dict(bucket=w, slot=i, path=a[i].argmax(-1).tolist(), malformed=3))
                outputs.append(dict(bucket=w, slot=i, ids=[131,131,symbol,137]))
            npy(folder/f"logits_{w}.npy", a)
        put(folder/"predictions.jsonl", h.replay.serialize(outputs))
        put(folder/"paths.jsonl", h.replay.serialize(paths))
        info = dict(tag=tag, env=self.lock["env"], lock=h.LOCK, inputs=self.pin, source=h.OBSERVER,
                    previous_inputs=self.lock["inputs"], previous_observer=self.lock["observer"],
                    pins=self.lock["models"][tag], loader=self.lock["loader"], emitter=self.lock["emitter"],
                    seed=1217+index, arm="logical", condition="both", dtype="float32", tf32=False, batch=32,
                    n=3, start=(self.zero+timedelta(seconds=30+2*index)).isoformat(),
                    batches=batches(self.sizes), malformed=9, peak_allocated=1024, peak_reserved=2048,
                    load_seconds=.2, prep_seconds=.01, warmup_seconds=.1)
        self._host(tag, info)

    def _host(self, tag, info):
        folder = self.emissions/tag
        names = ["predictions.jsonl", "paths.jsonl", *(f"logits_{w}.npy" for w in self.sizes)]
        info["files"] = {name:h.digest(folder/name) for name in names}
        put(folder/"summary.json", h.seal.encode(info))
        raw = "".join(f"{h.digest(folder/name)}  {name}\n" for name in ("summary.json", *names))
        put(self.emissions/(tag+".hashes"), raw.encode())

    def test_sources_and_fresh_lock(self):
        self.assertEqual(h.TAGS, ("both-1217", "both-1218", "both-1219"))
        self.assertTrue(all(h.digest(Path(m.__file__)) == pin for m,pin in h.previous.SCRIPTS.items()))
        self.assertEqual(h.counts(self.lab, self.pin), self.sizes)
        pin = h.freeze(self.lab, self.pin)
        data, tables, sizes = h._sealed(self.lab, self.pin, pin)
        self.assertEqual(data["source"], h.digest(Path(h.__file__)))
        self.assertEqual(data["runs"].keys(), set(h.TAGS))
        self.assertEqual(data["counts"], {"512":2,"1536":1})
        self.assertEqual([x.shape for x in h._blocks(tables, sizes)], [(2,3,128,165), (1,3,384,165)])
        with self.assertRaises(FileExistsError):
            h.freeze(self.lab, self.pin)
        with self.assertRaises(ValueError):
            h._sealed(self.lab, self.pin, digest("other"))

    def test_manifest_barriers(self):
        def check(doc):
            raw = doc if type(doc) is bytes else compact(doc)
            pin = put(self.inputs/"hashes.json", raw)
            with self.assertRaises(ValueError):
                h.counts(self.lab, pin)
        for change in (dict(n=2501), dict(n=True), dict(n=2), dict(note="extra"),
                       dict(buckets=self.doc["buckets"][::-1]), dict(version="changed")):
            check(dict(self.doc, **change))
        for change in (dict(width=512.), dict(n=0), dict(width=400), dict(sha256="0"),
                       dict(n=True), dict(data="stray")):
            doc = deepcopy(self.doc)
            doc["buckets"][0].update(change)
            check(doc)
        check(h.seal.encode(self.doc))
        check(b'{"n":3,'+compact(self.doc)[1:])
        put(self.inputs/"hashes.json", compact(self.doc))
        for pin in ("", self.pin.upper(), digest("wrong")):
            with self.assertRaises(ValueError):
                h.counts(self.lab, pin)
        put(self.inputs/"extra", b"")
        with self.assertRaises(ValueError):
            h.counts(self.lab, self.pin)

    def test_input_raw_bytes(self):
        path = self.inputs/"images_512.npy"
        a = np.load(path, allow_pickle=False)
        margin = a.copy()
        margin[1,3,-8] = 0
        for changed in (a[::-1], np.repeat(a[:1], 2, axis=0), a.astype(np.int8), margin, a[:, :, :-1]):
            doc = deepcopy(self.doc)
            doc["buckets"][0]["sha256"] = npy(path, changed)
            pin = put(self.inputs/"hashes.json", compact(doc))
            with self.assertRaises(ValueError):
                h.counts(self.lab, pin)
        parent = self.inputs.parent
        path.rename(parent/"linked.npy")
        path.symlink_to(parent/"linked.npy")
        with self.assertRaises(ValueError):
            h.counts(self.lab, pin)

    def test_chronology_identity_and_cost(self):
        tag = h.TAGS[1]
        info = json.loads((self.emissions/tag/"summary.json").read_bytes())
        for change in (dict(start=(self.zero+timedelta(seconds=30.2)).isoformat()),
                       dict(start=self.zero.replace(tzinfo=None).isoformat()), dict(batch=32.),
                       dict(seed=1219), dict(arm="other"), dict(env={}), dict(pins={}), dict(inputs="other"),
                       dict(previous_observer="other"), dict(other=5), dict(malformed=1), dict(malformed=9.),
                       dict(peak_allocated=True), dict(peak_reserved=16), dict(warmup_seconds=0.),
                       dict(batches=info["batches"][::-1]), dict(batches=info["batches"][:1])):
            self._host(tag, dict(info, **change))
            with self.assertRaises(ValueError):
                h.inventory(self.lab, self.pin)
        b = batches({768: 33})
        self.assertAlmostEqual(h._durations(dict(info, batches=b), {768:33})["forward"], .04)
        b[-1]["n"] = True
        with self.assertRaises(ValueError):
            h._durations(dict(info, batches=b), {768:33})

    def test_hashes_and_privacy(self):
        path = self.emissions/(h.TAGS[-1]+".hashes")
        original = path.read_bytes()
        for damaged in (original[:-1], original.replace(b"\n",b"\r\n"), original+b"\n", original[::-1]):
            put(path, damaged)
            with self.assertRaises(ValueError):
                h.inventory(self.lab, self.pin)
        put(path, original)
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            h.inventory(self.lab, self.pin)
        path.chmod(0o600)
        put(self.emissions/"unexpected", b"")
        with self.assertRaises(ValueError):
            h.inventory(self.lab, self.pin)

    def test_frames_and_logical_marker_alias(self):
        tag = h.TAGS[0]
        folder = self.emissions/tag
        info = json.loads((folder/"summary.json").read_bytes())
        p = folder/"logits_1536.npy"
        original = p.read_bytes()
        a = np.load(p, allow_pickle=False)
        bad = a.copy()
        bad[0,0,1] = np.inf
        for changed in (a.astype(np.float16), a[:, :-1], a[:, ::-1], bad):
            npy(p, changed)
            self._host(tag, info)
            with self.assertRaises(ValueError):
                h.inventory(self.lab, self.pin)
        put(p, original+b"x")
        self._host(tag, info)
        with self.assertRaises(ValueError):
            h.inventory(self.lab, self.pin)
        put(p, original)
        path = folder/"paths.jsonl"
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        for bad in (rows[:-1], rows[::-1], [dict(rows[0], slot=False), *rows[1:]]):
            put(path, h.replay.serialize(bad))
            self._host(tag, info)
            with self.assertRaises(ValueError):
                h.inventory(self.lab, self.pin)
        # Literal 131 aliases marker 162 after logical conversion. Argmax must still match.
        rows[-1]["path"][0:2] = [131,131]
        rows[-1]["malformed"] = 2
        put(path, h.replay.serialize(rows))
        self._host(tag, dict(info, malformed=8))
        with self.assertRaisesRegex(ValueError, "Greedy"):
            h.inventory(self.lab, self.pin)

    def test_changed_receipt_after_freeze(self):
        pin = h.freeze(self.lab, self.pin)
        tag = h.TAGS[-1]
        doc = json.loads((self.emissions/tag/"summary.json").read_bytes())
        doc["warmup_seconds"] += .01
        self._host(tag, doc)
        with self.assertRaisesRegex(ValueError, "Changed observation evidence"):
            h._sealed(self.lab, self.pin, pin)

    def test_all_widths_and_wide_only(self):
        plan = {512:1,768:1,1024:1,1280:33,1536:1}
        tables = [{w:np.full((n,w//4,165),i,np.float32) for w,n in plan.items()} for i in range(3)]
        sequence = []
        for a in h._blocks(tables, plan):
            sequence.append((a.shape[0], a.shape[2]))
            self.assertEqual(a[:, :, 0, 0].tolist(), [[0.,1.,2.]]*len(a))
        self.assertEqual(sequence, [(1,128),(1,192),(1,256),(32,320),(1,320),(1,384)])
        self.assertEqual(h._checks(plan,4,1.)["all_twelve"], 3)
        self.assertEqual(h._checks({1280:1,1536:1},4,1.)["all_twelve"], 0)
        lm = h.beam.CharacterLM([bytes([7,7])])
        for steps in (320,384):
            x = np.zeros((3,steps,165), np.float32)
            x[:, :, 0] = 40
            x[:, (0,1,-1), 7] = 80
            self.assertEqual(h.old.one(x,lm), {k:[7,7] for k in h.replay.KEYS})

    def test_trace_limits(self):
        for w in (0, 9, 1.0, True):
            with self.assertRaises(ValueError):
                h.decode(self.lab, self.pin, digest("x"), w)
        rows = [dict(bucket=768, slot=0, raw={key:[] for key in h.replay.KEYS})]
        runs = {tag:dict(files={"predictions.jsonl":sha256(h.seal.encode(dict(bucket=768,slot=0,ids=[]))).hexdigest()})
                for tag in h.TAGS}
        h._traces(rows, runs, {768:1})
        for bad in ([0], [True], [165], [1.], [2]*97):
            rows[0]["raw"]["beam"] = bad
            with self.assertRaises(ValueError):
                h._traces(rows, runs, {768:1})
        del rows[0]["raw"]["beam"]
        with self.assertRaises(ValueError):
            h._traces(rows, runs, {768:1})

    def test_native_compare_and_forged_decode(self):
        if not all(Path(p).is_file() and h.native.digest(p) == v for p,v in h.native.TOOLCHAIN.items()):
            self.skipTest("No pinned C++ toolchain")
        lm = h.beam.CharacterLM([bytes([131,131,5,137]), bytes([8,6,3,7])])
        table = h.ensemble.Prior(lm)
        # Rebuild the receipt for the synthetic prior before sealing.
        self.enterContext(patch.object(h.previous, "PRIOR", table.hash))
        self.enterContext(patch.object(h, "BOUNDS", table.bounds_sha256))
        self.enterContext(patch.object(h.beam, "fit_lm", return_value=lm))
        historic = self.lab/"variation61/emissions.lock"
        archive = json.loads(historic.read_bytes())
        archive["prior"] = table.hash
        self.enterContext(patch.object(h, "ARCHIVE", put(historic, h.seal.encode(archive))))
        pin = h.freeze(self.lab, self.pin)
        basic = self.enterContext(h.native.compiled())
        fast = self.enterContext(h.ensemble.compiled())
        self.enterContext(patch.object(h.native, "compiled", lambda: nullcontext(basic)))
        self.enterContext(patch.object(h.ensemble, "compiled", lambda: nullcontext(fast)))
        cpupin = h.decode(self.lab, self.pin, pin, workers=2)
        evidence = h.reviewed(self.lab, self.pin, pin)
        info = evidence["results"]["both"]
        self.assertEqual(info["summary"], cpupin)
        self.assertEqual(info["checks"]["all_twelve"], 2)
        self.assertEqual(info["checks"]["ensemble"], 3)
        folder = self.root/"both"
        path = folder/"traces.jsonl"
        self.assertEqual(h.digest(path), info["traces"])
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        self.assertTrue(all(set(row["raw"]) == set(h.replay.KEYS) for row in rows))
        with self.assertRaises(ValueError):
            h.decode(self.lab, self.pin, pin, workers=1)
        for i, key in ((0,"beam"), (2,"beam-1217"), (2,"logical-1217")):
            altered = deepcopy(rows)
            ids = altered[i]["raw"][key]
            if key.startswith("logical"):
                self.assertEqual(ids[0], 162)
                ids[0] = 131
            else:
                ids.append(11)
            summary = dict(info, traces=put(path, h.replay.serialize(altered)))
            del summary["summary"]
            put(folder/"summary.json", h.seal.encode(summary))
            with self.assertRaisesRegex(ValueError, "path disagreement"):
                h.reviewed(self.lab, self.pin, pin)
