"""Entirely invented #84 receipts. No GPU, model, private input or real timings."""
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from eval import streams84_verify as v, test_combined77_verify as fixture
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy", "regex"):
        raise
    v = None

SOURCE = b"# invented benchmark\n"
RUNNER = sha256(SOURCE).hexdigest()


def example(lock, gold, proof):
    # Preserve the invented clocks from #77, making both paths overlapping.
    doc = fixture.summary(lock, gold, proof)
    doc.update(version="streams84-v1", plan=v.PLAN, source=RUNNER, inherited=v.old.RUNNER)
    doc["setup"]["sizes"].update(device_input=8896512)
    doc["capture"]["sizes"].update(device_input=8896512, graph_output=91745280)
    doc["capture"]["shapes"] = [[lane, w, n] for lane in (0,1) for w,n in doc["capture"]["shapes"]]
    doc["eager"] = [dict(deepcopy(doc["eager"]), lanes=[lane]*24) for lane in (0,1)]
    for group in [doc["warmup"], *doc["pairs"]]:
        for row in group:
            dual = row["arm"] == "overlap"
            row.update(arm="overlap", lanes=[j%2 if dual else 0 for j in range(24)],
                       submit=row["submit"] + row["barrier"], barrier=0.)
    return doc


@unittest.skipUnless(v, "Requires NumPy and regex")
class Streams(unittest.TestCase):
    def setUp(self):
        self.traces, self.proof, self.lock, self.gold = fixture.example()
        self.doc = example(self.lock, self.gold, self.proof)

    def verify(self, doc):
        return v.verify(doc, self.gold, self.lock, self.proof, RUNNER)

    def reject(self, edits):
        for path, value in edits.items():
            with self.subTest(change=path), self.assertRaises(ValueError):
                doc = deepcopy(self.doc)
                row = doc
                for k in path[:-1]:
                    row = row[k]
                row[path[-1]] = value
                self.verify(doc)

    def test_complete(self):
        result = self.verify(self.doc)
        self.assertEqual(result["paired"]["decision"], "dual")
        self.assertEqual(result["paired"]["wins"], 12)
        self.assertEqual(result["paired"]["ratios"], [1.125]*12)
        self.assertEqual(result["paired"]["order_medians"], {"single_first":1.125, "dual_first":1.125})
        self.assertEqual(result["memory"]["samples"], 60)
        self.assertEqual(result["checked_passes"], 28)
        self.assertEqual(result["checked_lines"], 19656)
        self.assertEqual(result["checked_fp32_bytes"], 28*244569600)
        self.assertEqual(result["unique_graphs"], 12)
        self.assertEqual(result["replays"], 624)
        self.assertEqual(result["measured_replays"], 576)
        self.assertEqual(result["lane_replays"], [468, 156])
        self.assertEqual(result["measured_lane_replays"], [432, 144])
        self.assertEqual(result["pass_order"][:4], ["eager0", "eager1", "single", "dual"])
        self.assertEqual(result["pass_order"][4:], ["single", "dual", "dual", "single"]*6)
        self.assertEqual(result["extra_resident_bytes_vs77"],
                         dict(device_input=4448256, graph_output=45872640, total=50320896))
        self.assertEqual(result["traffic_bytes"]["pinned_output"], 244569600)
        self.assertEqual(result["measured"]["single"]["seconds"], [1.125]*12)
        self.assertEqual(result["measured"]["dual"]["lines_per_second"], 702.)
        self.assertEqual(result["measured"]["dual"]["median_seconds"]["decode"], .75)
        self.assertEqual(len(result["eager_seconds"]), 2)
        self.assertEqual(set(result["warmup_seconds"]), {"single","dual"})
        self.assertNotIn("private-example", json.dumps(result))

    def test_lanes_and_order(self):
        self.reject({("eager",):self.doc["eager"][:1], ("warmup",):self.doc["warmup"][::-1],
                     ("pairs",):self.doc["pairs"][:-1], ("pairs",1):self.doc["pairs"][0],
                     ("eager",0,"lanes"):[1]*24, ("eager",1,"lanes",23):0,
                     ("eager",1,"arm"):"overlap", ("eager",0,"replays"):24,
                     ("warmup",0,"lanes",0):False, ("warmup",1,"lanes"):[1,0]*12,
                     ("pairs",3,0,"lanes"):[0,1]*11, ("pairs",1,1,"lanes",2):0.,
                     ("pairs",6,0,"arm"):"serial", ("pairs",7,1,"lanes"):[0,1]*12,
                     ("pairs",11,0,"lanes",23):0, ("pairs",10,1,"replays"):23})
        del self.doc["eager"][0]["lanes"]
        with self.assertRaises(ValueError):
            self.verify(self.doc)

    def test_identity_and_bytes(self):
        self.reject({("version",):"combined77-v1", ("plan",):v.VERIFIER, ("inherited",):RUNNER,
                     ("source",):v.old.RUNNER, ("states","both-1218","seed"):1217, ("cpu_workers",):1,
                     ("cpu","prior"):"different", ("torch_threads",):True, ("tf32",):0, ("jobs",23,2):32,
                     ("eager",1,"checked","raw"):"", ("eager",0,"checked","malformed"):0,
                     ("warmup",1,"checked","logical"):"", ("pairs",5,0,"checked","triples"):"",
                     ("pairs",8,1,"checked","n"):701, ("pairs",10,0,"checked","logits","both-1219","768"):""})
        with self.assertRaises(ValueError):
            v.verify(self.doc, self.gold, self.lock, self.proof, "missing")

    def test_distinct_static_buffers_and_graphs(self):
        self.reject({("setup","sizes","device_input"):4448256, ("setup","sizes","graph_output"):91745280,
                     ("capture","sizes","graph_output"):45872640, ("capture","sizes","pinned_input"):47431680,
                     ("capture","sizes","pinned_output"):489139200, ("capture","shapes",7):[1,512,32],
                     ("capture","shapes",4,0):False, ("capture","shapes",11,2):32,
                     ("capture","shapes"):self.doc["capture"]["shapes"][:6]})
        # Enough for one set of graphs, insufficient for both resident sets.
        self.reject({("capture","memory","allocated"):150*2**20,
                     ("pairs",0,0,"after","allocated"):150*2**20, ("pairs",0,1,"after","allocated"):150*2**20})

    def test_resource_and_wall_time(self):
        self.reject({("eager",1,"after","process_peak_rss"):1024, ("final_memory","peak_reserved"):512*2**20,
                     ("pairs",4,0,"before","peak_allocated"):257*2**20,
                     ("pairs",9,1,"before","device_bytes"):48*2**30,
                     ("finished",):"2026-01-03T12:00:15+00:00", ("setup","seconds"):0.,
                     ("eager",1,"seconds"):1.0, ("warmup",0,"spans",3,1):math.nan,
                     ("pairs",0,1,"barrier"):-.01, ("pairs",10,0,"spans"):[], ("pairs",5,1,"clear_seconds"):0.})

    def test_free_memory_gate_all_phases(self):
        doc = self.doc
        records = [doc["load_memory"], doc["setup"]["memory"], doc["capture"]["memory"], doc["final_memory"]]
        for group in [doc["eager"], doc["warmup"], *doc["pairs"]]:
            for row in group:
                records.extend([row["before"], row["after"]])
        self.assertEqual(len(records), 60)
        for m in records:
            old = m["free_bytes"]
            m["free_bytes"] = 32*2**30-1
            paired = self.verify(doc)["paired"]
            self.assertTrue(paired["timing_pass"])
            self.assertFalse(paired["headroom_pass"])
            self.assertEqual(paired["decision"], "single")
            m["free_bytes"] = old
        records[1]["free_bytes"] = 32*2**30
        self.assertEqual(self.verify(doc)["paired"]["decision"], "dual")

    def test_gate_boundaries_and_pairs(self):
        def decide(seconds):
            return v.decision(seconds, [20.]*12, 32*2**30)
        self.assertEqual(decide([21.]*12)["decision"], "dual")
        self.assertEqual(decide([math.nextafter(21.,0.)]*12)["decision"], "single")
        self.assertEqual(decide([20.]*3+[23.]*9)["decision"], "dual")
        self.assertEqual(decide([20.]*4+[23.]*8)["decision"], "single")
        guarded = decide([16.,24.]*3+[24.]*6)
        self.assertEqual((guarded["decision"],guarded["wins"]), ("single",9))
        self.assertEqual(guarded["order_medians"], dict(single_first=1., dual_first=1.2))
        self.assertEqual(decide([19.]*6+[23.]*6)["leave_one_out"], [1.15]*6+[.95]*6)

    def test_synthetic_audit_and_pins(self):
        lab = Path(self.enterContext(TemporaryDirectory()))
        (lab/"streams84").mkdir(mode=0o700)

        def write(name, data):
            path = lab/name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o600)
            return sha256(data).hexdigest()

        old = v.old
        for name in ("STREAMS84.md","bench_combined77.py"):
            write("code/"+name, (old.seal.CODE/name).read_bytes())
        write("code/bench_streams84.py", SOURCE)
        self.enterContext(patch.object(old.seal, "CODE", lab/"code"))
        trace = write("variation61/native/both/traces.jsonl", b"".join(map(v.seal.encode, self.traces)))
        prior = dict(start="2026-01-03T11:00:00+00:00", seconds=2., files=dict(traces=trace))
        scores = write("scores/variation61.json", v.seal.encode(dict(decoders=dict(both=dict(native=prior)))))
        lock = write("variation61/models.lock", v.seal.encode(self.lock))
        gold = dict(self.gold, lock=lock)
        gold_pin = write("combined77/gold.json", v.seal.encode(gold))
        self.enterContext(patch.multiple(v.anchor, LOCK=lock, RESULTS=scores))
        self.enterContext(patch.object(old, "GOLD", gold_pin))
        ref = self.enterContext(patch.object(v.anchor, "reference", return_value=gold))
        pin = write("streams84/run/summary.json", v.seal.encode(example(self.lock, gold, self.proof)))
        receipt = write("streams84/host.sha256", f"{pin}  summary.json\n".encode())
        report = v.audit(lab, receipt, RUNNER)
        ref.assert_called_once_with(lab)
        self.assertEqual((report["host"], report["summary"], report["runner"]), (receipt,pin,RUNNER))
        self.assertEqual(report["paired"]["decision"], "dual")
        self.assertNotIn("private-example", json.dumps(report))
        for bad in (pin, old.RUNNER):
            with self.assertRaises(ValueError):
                v.audit(lab, receipt, bad)
        with self.assertRaises(ValueError):
            v.audit(lab, pin, RUNNER)
        for name in ("streams84/host.sha256","streams84/run/summary.json","combined77/gold.json",
                     "code/bench_streams84.py","code/STREAMS84.md","code/bench_combined77.py",
                     "variation61/native/both/traces.jsonl"):
            path = lab/name
            original = path.read_bytes()
            write(name, original+b" ")
            with self.subTest(file=name), self.assertRaises(ValueError):
                v.audit(lab, receipt, RUNNER)
            write(name, original)


if __name__ == "__main__":
    unittest.main()
