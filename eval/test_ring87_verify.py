"""CPU-only invented 16-process timing experiments with corrupt evidence controls."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from eval import ring87_verify as v, test_combined77_verify as previous
except ModuleNotFoundError as exc:
    if exc.name not in ("numpy","regex"):
        raise
    v = None


DEVICE = "GPU-"+"0"*36
START = datetime(2026,1,1,tzinfo=timezone.utc)


def sample(when, mib=45000):
    return f"{when.isoformat(timespec='microseconds')}\n{DEVICE}\n{mib}\n".encode()


def memory():
    return {k:x*2**20 for k,x in dict(allocated=256,reserved=512,peak_allocated=256,peak_reserved=512,
            free_bytes=44000,device_bytes=45457,process_peak_rss=3072).items()}


def events(cap, lane=None, step=1/128):
    cursor, table = 0., []
    for index in range(24+cap):
        if index >= cap:
            table[index-cap].extend([cursor+step,cursor+2*step,cursor+3*step])
            cursor += 3*step
        if index < 24:
            cursor += step
            table.append([index,index%cap,index%2 if lane is None else lane,cursor])
    return dict(lane=lane,events=table,seconds=cursor+step,clear=.01,verification=.03,
                before=memory(),after=memory())


def example():
    _, proof, lock, gold = previous.example()
    proof = dict(proof,malformed=0)
    checked = {k:r for k,r in proof.items() if k != "logits"}
    docs = []
    for j in range(16):
        p,i = divmod(j,2)
        mode = "four" if (p+i)%2 else "full"
        head = v.old.fixed(lock,gold)
        base = START+timedelta(seconds=20*j)
        start, end = base+timedelta(seconds=2),base+timedelta(seconds=14)
        cap = 24 if mode == "full" else 4
        step = 9/1024 if cap == 24 else 8/1024
        rows = [dict(events(cap,k if k < 2 else None,step),checked=checked.copy()) for k in range(8)]
        doc = dict(head,version="ring87-v1",source=v.RUNNER,plan=v.PLAN,base=v.BASE,
                   inherited=dict(source=v.BASE,plan=v.streams.PLAN,inherited=v.old.RUNNER),
                   pair=p+1,position=i+1,mode=mode,started=start.isoformat(),finished=end.isoformat(),
                   load_seconds=.1,decoder_seconds=.25,load_memory=memory(),eager=rows[:2],warmup=rows[2],
                   setup=dict(seconds=.1,sizes=v.sizes(mode,False),memory=memory()),
                   capture=dict(seconds=.5,sizes=v.sizes(mode,True),memory=memory(),shapes=v.streams.SHAPES),
                   trials=rows[3:],final_memory=memory())
        docs.append((doc,sample(start-timedelta(seconds=1)),sample(end+timedelta(seconds=1)),
                     sha256(v.seal.encode(doc)).hexdigest()))
    return docs,lock,gold,proof,START


@unittest.skipUnless(v, "Use the NumPy test environment")
class Audit(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(v,"DEVICE",sha256(DEVICE.encode()).hexdigest()))
        self.params = example()

    def test_whole_experiment(self):
        result = v.verify(*self.params)
        self.assertEqual(result["checked_passes"],128)
        self.assertEqual(result["checked_lines"],128*702)
        self.assertEqual(result["measured_lines"],80*702)
        self.assertEqual(result["checked_fp32_bytes"],128*244569600)
        self.assertEqual(result["measured_replays"],1920)
        self.assertEqual(result["replays"],2304)
        self.assertEqual(result["pinned_bytes"],dict(full=268285440,four=71172096))
        self.assertEqual(result["transfers_per_pass"],dict(h2d=23715840,d2h=244569600))
        self.assertEqual(result["paired"]["ratios"],[1.125]*8)
        self.assertEqual(result["paired"]["decision"],"four")
        self.assertEqual(result["measured"]["four"]["cadence_seconds"],dict(median=4/128,p95=4/128))
        self.assertEqual(result["measured"]["full"]["median_seconds"]["hash"],24*9/1024)
        self.assertEqual(result["memory"]["samples"],320)
        self.assertEqual(result["memory"]["host_samples"],32)
        self.assertEqual(result["measured"]["four"]["memory"]["samples"],80)
        self.assertNotIn(DEVICE,json.dumps(result))

    def test_stamps(self):
        row = events(4)
        table = row["events"]
        durations, gaps = v.timeline(table,"four",None,row["seconds"])
        self.assertEqual(gaps,[7/128]+[4/128]*20+[3/128]*3)
        self.assertEqual(durations,dict(submit=24/128,wait=24/128,hash=24/128,decode=24/128,drain=1/128))
        self.assertEqual(v.cadence(range(960)),dict(median=479.5,p95=911))
        for j,field,value in ((0,0,False),(1,1,0),(23,2,0),(4,3,table[0][6]),(0,4,table[3][3]-1/128),
                              (1,4,table[4][3]),(1,5,float("nan")),(3,5,table[3][6]),
                              (23,6,row["seconds"]),(22,6,0.0),(20,1,0.0),(10,6,True)):
            changed = deepcopy(table)
            changed[j][field] = value
            with self.subTest(event=j,field=field),self.assertRaises(ValueError):
                v.timeline(changed,"four",None,row["seconds"])

    def test_reject_bad_receipts(self):
        mutations = [(("mode",),"four"),(("pair",),True),(("position",),2),(("tf32",),0),
                     (("source",),v.BASE),(("inherited","source"),v.RUNNER),(("trials",),[]),
                     (("capture","sizes","slots",1),3200),(("setup","sizes","pinned_output"),244569600.),
                     (("capture","sizes","graph_output"),45872640),(("capture","shapes",8,0),0),
                     (("eager",1,"lane"),True),(("trials",0,"before","peak_allocated"),257*2**20),
                     (("trials",2,"after","free_bytes"),46000*2**20),(("warmup","checked","malformed"),False),
                     (("trials",3,"checked","triples"),"x"*64),(("eager",0,"checked","n"),701),
                     (("warmup","checked","raw"),"moved"),(("trials",4,"events",23,2),0),
                     (("final_memory","process_peak_rss"),1024),(("decoder_seconds",),15.0)]
        for path,value in mutations:
            with self.subTest(field=path), self.assertRaises(ValueError):
                doc = deepcopy(self.params[0][0][0])
                node = doc
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                docs = [((doc,)+self.params[0][0][1:]),*self.params[0][1:]]
                v.verify(docs,*self.params[1:])

    def test_pairing(self):
        docs,lock,gold,proof,earlier = self.params
        for changed in (docs[1:],docs[::-1],[docs[0],*docs[:-1]]):
            with self.assertRaises(ValueError):
                v.verify(changed,lock,gold,proof,earlier)
        with self.assertRaises(ValueError):
            v.verify(docs,lock,gold,dict(proof,malformed=1),earlier)
        with self.assertRaises(ValueError):
            v.verify(docs,lock,gold,proof,earlier+timedelta(seconds=2))
        doc,start,end,pin = docs[0]
        docs[0] = doc,start,end.replace(b"45000",b"32767"),pin
        self.assertEqual(v.verify(*self.params)["paired"]["decision"],"full")
        docs[0] = doc,start.replace(b"45000",b"42999"),end,pin
        with self.assertRaises(ValueError):
            v.verify(*self.params)

    def test_exact_boundaries_and_orders(self):
        free = 32*2**30
        a,b = [19.]*8,[20.]*8
        self.assertEqual(v.decision(a,b,free)["decision"],"four")
        self.assertEqual(v.decision(a,b,free-1)["decision"],"full")
        alt = v.decision([18.,22.]*4,b,free)
        self.assertEqual(alt["median_ratio"],1.)
        self.assertEqual(alt["decision"],"full")
        self.assertEqual(alt["order_medians"],dict(full_first=.9,four_first=1.1))
        self.assertEqual(alt["leave_one_out"],[1.1,.9]*4)
        for seq in ([0.]*8,[True]*8,[19.]*7,[float("inf")]*8):
            with self.assertRaises(ValueError):
                v.decision(seq,b,free)

    def test_transfer(self):
        def save(path,data):
            path.write_bytes(data)
            path.chmod(0o600)
            return sha256(data).hexdigest()
        root = Path(self.enterContext(TemporaryDirectory()))
        output = root/"output"
        output.mkdir(mode=0o700)
        digest = b""
        for index,(doc,opening,closing,_) in enumerate(self.params[0]):
            folder = output/f"pair-{index//2+1:02d}-{1+index%2}"
            folder.mkdir(mode=0o700)
            (folder/"run").mkdir(mode=0o700)
            data = [v.seal.encode(doc),opening,closing,b"",f"{DEVICE}, NVIDIA L40S, 46068\n".encode()]
            for name,raw in zip(v.FILES,data,strict=True):
                key = save(folder/name,raw)
                digest += f"{key}  {folder.name}/{name}\n".encode()
        pin = save(root/"host.sha256",digest)
        self.assertEqual(v.transfer(root,pin),self.params[0])
        path = folder/"run.log"
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            v.transfer(root,pin)
        save(path,b"amended")
        with self.assertRaises(ValueError):
            v.transfer(root,pin)
        save(path,b"")
        with self.assertRaises(ValueError):
            v.transfer(root,save(root/"host.sha256",digest.rstrip()))

    def test_aggregate_audit_binds_prior(self):
        lab = Path(self.enterContext(TemporaryDirectory()))

        def put(name,data):
            file = lab/name
            file.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            file.write_bytes(data)
            file.chmod(0o600)
            return sha256(data).hexdigest()

        docs, lock, gold, _, _ = self.params
        trace = [dict(bucket=w,slot=i,raw=dict(beam_lm=[2])) for w,i in v.old.SLOTS]
        raw = b"".join(map(v.seal.encode,trace))
        logical = b"".join(v.seal.encode(dict(bucket=w,slot=i,ids=[2])) for w,i in v.old.SLOTS)
        lock_pin = put("variation61/models.lock",v.seal.encode(lock))
        gold.update(lock=lock_pin,logical=sha256(logical).hexdigest(),
                    raw=sha256(json.dumps([[2]]*702,separators=(",",":")).encode()).hexdigest())
        gold_pin = put("ring87/gold.json",v.seal.encode(gold))
        package = put("ring87/bundle.sha256",b"invented package")
        trace_pin = put("variation61/native/both/traces.jsonl",raw)
        prior = dict(start=(START-timedelta(seconds=1)).isoformat(),seconds=1.,files=dict(traces=trace_pin))
        scores = put("scores/variation61.json",v.seal.encode(dict(decoders=dict(both=dict(native=prior)))))
        self.enterContext(patch.multiple(v.anchor,LOCK=lock_pin,RESULTS=scores,reference=lambda _:gold))
        self.enterContext(patch.object(v.old,"GOLD",gold_pin))
        self.enterContext(patch.object(v,"PACKAGE",package))
        self.enterContext(patch.object(v,"transfer",return_value=docs))
        for doc,_,_,_ in docs:
            doc.update(gold=gold_pin,states=v.old.fixed(lock,gold)["states"])
            for row in [*doc["eager"],doc["warmup"],*doc["trials"]]:
                row["checked"].update(raw=gold["raw"],logical=gold["logical"])
        result = v.audit(lab,"a"*64)
        self.assertEqual(result["gold"],gold_pin)
        self.assertEqual(result["checked"]["logical"],gold["logical"])
        self.assertNotIn("private-example",json.dumps(result))
        put("variation61/native/both/traces.jsonl",raw+b" ")
        with self.assertRaises(ValueError):
            v.audit(lab,"a"*64)


if __name__ == "__main__":
    unittest.main()
