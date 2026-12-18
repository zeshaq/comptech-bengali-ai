"""Invented, CPU-only study 77 receipts. Neither the GPU runner nor a model is imported."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from eval import combined77_verify as v
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "regex"):
        raise
    v = None


def digest(data):
    return sha256(data).hexdigest()


def example():
    traces, logical = [], b""
    for w, n in ((512, 242), (768, 394), (1024, 66)):
        for i in range(n):
            ids = [2, 162, 163, 164] if i == 0 else []
            traces.append(dict(bucket=w, slot=i, raw=dict(beam_lm=ids)))
            logical += v.seal.encode(dict(bucket=w, slot=i, ids=[2, 131, 136, 137] if ids else []))
    winners = [r["raw"]["beam_lm"] for r in traces]
    logits = {t: {str(w): digest(f"{t}/{w}".encode()) for w in (512,768,1024)} for t in v.TAGS}
    proof = dict(triples=digest(b"packed"), raw=digest(json.dumps(winners, separators=(",", ":")).encode()),
                 logical=digest(logical), n=702, malformed=9, logits=logits)
    pins = {t: {k: digest((t+k).encode()) for k in ("config", "training", "weights")} for t in v.TAGS}
    lock = dict(observer="observer", loader="loader", emitter="emitter", models=pins, inputs=v.seal.BLIND,
                env=dict(gpu="private-example", cuda="12.8"))
    cpu = dict(prior="prior", bounds="bounds", libc=["glibc", "2"], binary="binary")
    gold = dict(lock=v.anchor.LOCK, inputs=v.seal.BLIND, cpu=dict(cpu, smoke=12),
                models={t: dict(weights=pins[t]["weights"], logits=logits[t]) for t in v.TAGS},
                raw=proof["raw"], logical=proof["logical"], triples=proof["triples"])
    return traces, proof, lock, gold


def summary(lock, gold, proof):
    def memory(peak=512):
        return {k: x*2**20 for k,x in dict(allocated=256, reserved=512, peak_allocated=256, peak_reserved=peak,
                device_bytes=46080, free_bytes=44000, process_peak_rss=3072).items()}

    def one(name):
        overlap = name == "overlap"
        return dict(arm=name, seconds=1. if overlap else 1.125, submit=.125, barrier=0. if overlap else .125,
                    spans=[[1/256, 1/32] for _ in range(24)], drain=1/32, clear_seconds=.015625,
                    check_seconds=.0625, before=memory(), after=memory(1024), replays=0 if name=="eager" else 24,
                    checked=deepcopy(proof))

    sizes = dict(pageable_h2d=23715840, pinned_input=23715840, pinned_output=244569600,
                 device_input=4448256, graph_output=0)
    shapes = [[512,32], [512,18], [768,32], [768,10], [1024,32], [1024,2]]
    return dict(**deepcopy(v.fixed(lock, gold)), started="2026-01-03T12:00:00+00:00",
                finished="2026-01-03T12:01:00+00:00", load_memory=memory(), final_memory=memory(1024),
                setup=dict(seconds=.125, sizes=sizes, memory=memory()), load_seconds=1., decoder_seconds=.5,
                capture=dict(seconds=.25, sizes=dict(sizes, graph_output=45872640), shapes=shapes, memory=memory()),
                eager=one("eager"), warmup=[one("serial"), one("overlap")],
                pairs=[[one("serial"), one("overlap")][::(-1 if i%2 else 1)] for i in range(12)])


@unittest.skipIf(v is None, "Requires NumPy and regex")
class Verify(unittest.TestCase):
    def setUp(self):
        self.rows, self.proof, self.lock, self.gold = example()
        self.doc = summary(self.lock, self.gold, self.proof)

    def reject(self, changes):
        for path, value in changes.items():
            with self.subTest(path=path), self.assertRaises(ValueError):
                doc = deepcopy(self.doc)
                obj = doc
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                v.verify(doc, self.gold, self.lock, self.proof)

    def test_complete(self):
        self.assertEqual(v.proof(self.gold, self.rows), self.proof)
        self.assertEqual([n for w,i,n in self.doc["jobs"] if n < 32], [18,10,2])
        result = v.verify(self.doc, self.gold, self.lock, self.proof)
        self.assertEqual(result["paired"]["decision"], "overlap")
        self.assertEqual(result["paired"]["ratios"], [1.125]*12)
        self.assertEqual(result["replays"], 624)
        self.assertEqual(result["measured_replays"], 576)
        self.assertEqual(result["checked_fp32_bytes"], 27*244569600)
        self.assertEqual(result["checked_lines"], 27*702)
        self.assertEqual(result["memory"]["samples"], 58)
        self.assertEqual(result["memory"]["peak_reserved"], 1024*2**20)
        self.assertEqual(result["memory"]["observed_min_free_bytes"], 44000*2**20)
        self.assertEqual(result["measured"]["overlap"]["lines_per_second"], 702.)
        self.assertEqual(result["measured"]["serial"]["median_seconds"]["decode"], .75)
        self.assertNotIn("private-example", json.dumps(result))

    def test_archive(self):
        for rows in (self.rows[:-1], list(reversed(self.rows))):
            with self.assertRaises(ValueError):
                v.proof(self.gold, rows)
        for ids in ([2,131,136,137], [True], [165], [0], [2]*129):
            self.rows[0]["raw"]["beam_lm"] = ids
            with self.assertRaises(ValueError):
                v.proof(self.gold, self.rows)

    def test_identity_and_schedule(self):
        self.reject({("states", "both-1218", "env", "cuda"): "12.9", ("states", "both-1219", "seed"): 1217,
                     ("states", "both-1217", "pins", "training"): "stale", ("torch_threads",): True,
                     ("source",): "other", ("cpu", "prior"): "", ("cpu", "smoke"): 12, ("tf32",): 0,
                     ("jobs", 23, 2): 32, ("setup", "sizes", "graph_output"): 45872640,
                     ("capture", "shapes", 5, 1): 10, ("capture", "sizes", "pinned_output"): 4,
                     ("warmup", 0, "arm"): "overlap", ("pairs",): self.doc["pairs"][:-1],
                     ("pairs", 1): self.doc["pairs"][0], ("pairs", 3, 0, "replays"): 23,
                     ("eager", "replays"): False, ("eager", "checked", "malformed"): 0,
                     ("warmup", 1, "checked", "triples"): "", ("pairs", 1, 1, "checked", "raw"): "",
                     ("pairs", 11, 0, "checked", "logical"): "", ("pairs", 5, 0, "checked", "n"): 701,
                     ("pairs", 7, 0, "checked", "logits", "both-1218", "768"): "different"})

    def test_clocks_and_resources(self):
        self.reject({("finished",): "2026-01-03T12:00:20+00:00",
                     ("started",): "2026-01-03T12:00:00", ("load_seconds",): math.inf,
                     ("decoder_seconds",): True, ("capture", "seconds"): 0., ("setup", "seconds"): -2.,
                     ("pairs", 1, 0, "barrier"): -1., ("pairs", 2, 0, "drain"): .0002,
                     ("pairs", 5, 1, "submit"): False, ("pairs", 0, 0, "seconds"): .999,
                     ("warmup", 1, "spans", 0, 0): math.nan, ("warmup", 0, "spans", 1, 1): 0.,
                     ("pairs", 11, 0, "spans"): [], ("eager", "check_seconds"): -1.,
                     ("eager", "clear_seconds"): 0., ("pairs", 2, 1, "before", "peak_reserved"): 2**30,
                     ("pairs", 3, 0, "after", "process_peak_rss"): 2**20, ("load_memory", "reserved"): 4,
                     ("setup", "memory", "device_bytes"): 48*2**30, ("final_memory", "peak_reserved"): 512*2**20,
                     ("capture", "memory", "free_bytes"): 46080*2**20, ("final_memory","peak_allocated"): True})

    def test_unrounded_gates_and_orders(self):
        def gate(values):
            return v.decision(values, [20.]*12)
        self.assertEqual(gate([21.]*12)["decision"], "overlap")
        self.assertEqual(gate([math.nextafter(21.,0.)]*12)["decision"], "serial")
        self.assertEqual(gate([20.]*3+[23.]*9)["decision"], "overlap")
        self.assertEqual(gate([20.]*4+[23.]*8)["decision"], "serial")
        result = gate([16.,24.]*3 + [24.]*6)
        self.assertEqual((result["decision"],result["wins"]), ("serial", 9))
        self.assertEqual(result["order_medians"], {"serial_first": 1., "overlap_first": 1.2})
        self.assertEqual(gate([19.]*6+[23.]*6)["leave_one_out"], [1.15]*6+[.95]*6)

    def test_full_audit_without_reading_real_outputs(self):
        with TemporaryDirectory() as directory:
            lab = Path(directory)

            def save(name, data):
                path = lab/name
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                path.write_bytes(data)
                path.chmod(0o600)
                return digest(data)

            trace = save("variation61/native/both/traces.jsonl", b"".join(map(v.seal.encode, self.rows)))
            prior = dict(start="2026-01-03T11:00:00+00:00", seconds=2., files=dict(traces=trace))
            results = save("scores/variation61.json", v.seal.encode(dict(decoders=dict(both=dict(native=prior)))))
            lock = save("variation61/models.lock", v.seal.encode(self.lock))
            gold = dict(self.gold, lock=lock)
            expected = save("combined77/gold.json", v.seal.encode(gold))
            with patch.object(v.anchor, "reference", return_value=gold) as reference, \
                    patch.multiple(v.anchor, LOCK=lock, RESULTS=results), patch.object(v, "GOLD", expected):
                pin = save("combined77/run/summary.json", v.seal.encode(summary(self.lock, gold, self.proof)))
                receipt = save("combined77/host.sha256", f"{pin}  summary.json\n".encode())
                report = v.audit(lab, receipt)
                reference.assert_called_once_with(lab)
                self.assertEqual((report["host"], report["summary"]), (receipt, pin))
                self.assertEqual(report["paired"]["decision"], "overlap")
                self.assertNotIn("private-example", json.dumps(report))
                save("variation61/native/both/traces.jsonl", b"")
                with self.assertRaises(ValueError):
                    v.audit(lab, receipt)

    def test_private_receipt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"run").mkdir(mode=0o700)
            def save(name, data):
                path = root/name
                path.write_bytes(data)
                path.chmod(0o600)
                return digest(data)
            pin = save("run/summary.json", v.seal.encode(self.doc))
            receipt = save("host.sha256", f"{pin}  summary.json\n".encode())
            self.assertEqual(v.transfer(root, receipt), (pin,self.doc))
            with self.assertRaises(ValueError):
                v.transfer(root, pin)
            save("run/summary.json", b"{}\n")
            with self.assertRaises(ValueError):
                v.transfer(root, receipt)
            for data in (b'{"ok": true, "ok": true}\n', b'{"ok": NaN}\n'):
                pin = save("run/summary.json", data)
                with self.assertRaises(ValueError):
                    v.transfer(root, save("host.sha256", f"{pin}  summary.json\n".encode()))
            pin = save("run/summary.json", v.seal.encode(self.doc))
            for suffix in ("  summary.json", "  run/summary.json\n", "  summary.json\n\n"):
                with self.assertRaises(ValueError):
                    v.transfer(root, save("host.sha256", (pin+suffix).encode()))
            save("host.sha256", f"{pin}  summary.json\n".encode())
            save("run/extra", b"")
            with self.assertRaises(ValueError):
                v.transfer(root, receipt)
