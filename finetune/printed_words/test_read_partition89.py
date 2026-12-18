"""CPU checks of blind scoring, exact tie semantics and CTC chunk equivalence on invented bands."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


READY = all(find_spec(k) for k in ("numpy","torch","PIL","safetensors"))
if READY:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    import scratch_net
    import read_partition89 as read


def example(n):
    x = np.full((24,max(12,8*n+8)),231,dtype=np.uint8)
    for i in range(n):
        x[1+i%3:22,5+8*i:10+8*i] = 18
    return read.ink.Line.observe(x)


@unittest.skipUnless(READY,"Requires printed training environment")
class Reading(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(89)
        self.model = scratch_net.PrintedModel("ক১7").eval()
        self.heads = dict(varied=read.archived.network.Network("varied").eval(),
                          **{a:read.net.Network(a).eval() for a in read.net.ARMS})

    def test_exact_control(self):
        with TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder/"config.json").write_bytes(b"{}")
            meta = dict(config=read.digest(folder/"config.json"))
            model = self.heads["varied"]
            save_file(model.state_dict(),folder/"context.safetensors",metadata=meta)
            loaded = read.load(folder,"varied",read.trial.fingerprint(model),"cpu")
            self.assertIs(type(loaded),type(model))
            self.assertEqual(loaded.arm,"varied")
            x = torch.rand((3,7,134))
            mask = torch.arange(7) < torch.tensor([0,4,7])[:,None]
            expected = model(x,mask)
            x[~mask] = float("nan")
            with torch.inference_mode():
                self.assertTrue(torch.equal(loaded(x,mask),expected))
                rows = read.classify(dict(self.heads,varied=loaded),x,mask)
            self.assertEqual([r["varied"]["logits"] for r in rows],
                             [values[valid].tolist() for values,valid in zip(expected,mask,strict=True)])

    def test_equivalence(self):
        # 1,053 gaps split inside a line at position 1024.
        lines = [example(n) for n in [0,1,4]+[51]*21]
        with torch.inference_mode():
            previous = read.obs.decisions("context",self.model,self.heads["varied"],lines,"cpu")
            x,mask = read.encode(lines,self.model,"cpu")
            rows = read.classify(self.heads,x,mask)
            current = [v for r in rows for v in r["varied"]["logits"]]
            self.assertEqual(current,previous)
            self.assertEqual(len(current),1053)
            for line,r in zip(lines,rows,strict=True):
                for k,v in r.items():
                    self.assertEqual(len(v["cuts"]),len(line.gaps))
                    self.assertEqual(len(v["margins"]),len(line.gaps))
                    if k != "joint":
                        self.assertEqual(v["cuts"],[x >= 0 for x in v["margins"]])
                    else:
                        self.assertEqual(len(v["spans"]),len(line.gaps)+1)

    def test_zero_ties(self):
        for head in self.heads.values():
            torch.nn.init.zeros_(head.output[-1].weight)
            torch.nn.init.zeros_(head.output[-1].bias)
        with torch.inference_mode():
            line = example(3)
            row, = read.classify(self.heads,*read.encode([line],self.model,"cpu"))
            self.assertTrue(all(v["tied"] for v in row.values()))
            self.assertEqual(row["varied"]["cuts"],[True]*2)
            self.assertEqual(row["unary"]["cuts"],[True]*2)
            self.assertEqual(row["joint"]["margins"],[0.,0.])
            self.assertEqual(row["joint"]["cuts"],[False]*2)
            one, = read.recognize(self.model,[line],[row["joint"]],"cpu")
            self.assertEqual(len(one),1)
            self.assertEqual(one[0]["box"],list(line.extent))
            with self.assertRaises(ValueError):
                read.recognize(self.model,[line],[dict(cuts=[0,1])],"cpu")

    def test_empty_batch(self):
        lines = [example(n) for n in (0,1,0,1)]
        with torch.inference_mode():
            data = read.classify(self.heads,*read.encode(lines,self.model,"cpu"))
            for m in self.heads:
                row = [d[m] for d in data]
                self.assertTrue(all(not v["tied"] and not v["cuts"] and not v["margins"] for v in row))
                self.assertEqual(list(map(len,read.recognize(self.model,lines,row,"cpu"))),[0,1,0,1])

    def test_ctc_tail(self):
        # One full 192-word chunk and one nonempty tail, including genuine blanks.
        lines = [example(n) for n in (0,1,79,45,0,88,3,0)]
        flags = [dict(cuts=[True]*len(line.gaps)) for line in lines]
        with torch.inference_mode():
            previous = read.obs.read_regions(self.model,lines,[1.]*sum(len(line.gaps) for line in lines),"cpu")
            results = read.recognize(self.model,lines,flags,"cpu")
        self.assertEqual(results,[p["words"] for p in previous])
        self.assertEqual(sum(len(row) for row in results),216)

    def test_loader(self):
        with TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder/"config.json").write_bytes(b"{}")
            model = self.heads["joint"]
            f = folder/"context.safetensors"
            meta = dict(config=read.digest(folder/"config.json"))
            with torch.no_grad():
                model.query.weight[0,0] = 1.
                model.width.weight[0,0] = 1.
            state = read.trial.fingerprint(model)
            save_file(model.state_dict(),f,metadata=meta)
            loaded = read.load(folder,"joint",state,"cpu")
            self.assertFalse(loaded.training)
            self.assertEqual(read.trial.fingerprint(loaded),state)
            # State identity alone cannot distinguish the objective. The lock binds that too.
            with self.assertRaises(ValueError):
                read.load(folder,"joint","x","cpu")
            save_file(model.state_dict(),f,metadata=dict(config="wrong"))
            with self.assertRaises(ValueError):
                read.load(folder,"joint",state,"cpu")
            bad = dict(model.state_dict())
            bad["key.weight"] = bad["key.weight"].double()
            save_file(bad,f,metadata=meta)
            with self.assertRaises(ValueError):
                read.load(folder,"joint",state,"cpu")


if __name__ == "__main__":
    unittest.main()
