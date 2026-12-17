"""Only synthetic tensors and temporary receipts. All CUDA execution is replaced by CPU test doubles."""
from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

READY = all(find_spec(p) for p in ("torch","safetensors","numpy"))
if READY:
    import numpy as np
    from safetensors.torch import save_file
    import torch
    import emit_variation as observer


def digest(data):
    return sha256(data).hexdigest()


def write(path, obj):
    raw = (json.dumps(obj, sort_keys=True)+"\n").encode()
    path.write_bytes(raw)
    return digest(raw)


@unittest.skipUnless(READY, "Torch, NumPy and safetensors required")
class Observation(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        base = Path(self.temp)
        self.state = base/"state"
        self.state.mkdir()
        self.args = Namespace(checkpoint=self.state, lock=base/"lock.json", out=base/"out",
                              blind=base/"blind", tag=observer.TAGS[0])
        self.args.blind.mkdir()
        self.env = dict(gpu=observer.GPU, device="NVIDIA L40S", torch="2.8.0+cu128",
                        cuda="12.8", cudnn=999, source=observer.TRAINING["line_crnn.py"],
                        order=observer.TRAINING["order.py"])
        # Import-time decorators still use real CPU inference mode. Device and
        # precision controls record calls without initializing a GPU.
        self.runtime = Namespace(
            manual_seed=Mock(), float32=torch.float32, uint8=torch.uint8, isfinite=torch.isfinite,
            backends=Namespace(cudnn=Namespace(),cuda=Namespace(matmul=Namespace())),
            cuda=Namespace(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                           max_memory_allocated=Mock(return_value=10), max_memory_reserved=Mock(return_value=20)))
        for module in (observer,observer.archive):
            self.enterContext(patch.object(module, "torch", self.runtime))
        self.enterContext(patch.object(observer.net,"environment",return_value=self.env))
        self.enterContext(patch.object(torch.Tensor,"cuda",lambda x:x))
        self.enterContext(patch.object(torch.nn.Module,"cuda",lambda x:x))
        self.enterContext(patch.dict("os.environ",HF_HUB_OFFLINE="1"))

    def seal(self, tag, config_update=None, training_update=None):
        condition, seed = tag.split("-")
        self.args.tag = tag
        config = dict(env=self.env,version=observer.net.NAME,inputs=observer.net.TRAIN_PIN,
                      scripts=dict(observer.TRAINING),condition=condition,seed=int(seed),
                      arm="logical",extra_seed=int(seed)+61000,dtype="bfloat16",tf32=False,n=11234,
                      params=6766725,batch=64,warmup_steps=537,peak_lr=.0012)
        config.update(config_update or {})
        payload = b"invented-checkpoint-"+tag.encode()
        (self.state/"lines.safetensors").write_bytes(payload)
        report = dict(config,steps=11456,weights=digest(payload),
                      epochs=[dict(epoch=i,steps=i*179) for i in range(1,65)])
        report.update(training_update or {})
        models = {t:{k:digest((t+k).encode()) for k in ("config","training","weights")} for t in observer.TAGS}
        models[tag] = dict(weights=digest(payload), config=write(self.state/"config.json",config),
                           training=write(self.state/"training.json",report))
        lock = dict(version=observer.net.NAME,inputs=observer.net.BLIND_PIN,loader=observer.LOADER,
                    emitter=observer.EMITTER,observer=observer.net.digest(Path(observer.__file__)),
                    schedule=list(observer.TAGS),env=self.env,models=models,extra="opaque-study-receipt")
        self.args.pin = write(self.args.lock,lock)
        return lock

    def test_twelve_sources(self):
        expected = ("original shape both stroke", "shape stroke original both", "stroke both shape original")
        self.assertEqual(observer.TAGS,tuple(f"{c}-{s}" for s,row in enumerate(expected,1217)
                                             for c in row.split()))
        for name,pin in observer.TRAINING.items():
            self.assertEqual(observer.net.digest(Path(observer.__file__).with_name(name)),pin)
        for tag in observer.TAGS:
            lock = self.seal(tag)
            identity = observer.verify(self.args)
            self.assertEqual(identity["pins"],lock["models"][tag])
            self.assertEqual(identity["tag"],f"{identity['condition']}-{identity['seed']}")
            self.assertEqual(identity["arm"],"logical")

    def test_bad_lock_precedes_blind_inputs(self):
        lock = self.seal(self.args.tag)
        altered = deepcopy(lock["models"])
        altered[observer.TAGS[3]] = altered[observer.TAGS[1]]
        with patch.object(observer.net,"load") as blind:
            for change in (dict(schedule=lock["schedule"][::-1]),dict(models=altered),dict(models={}),
                           dict(inputs=observer.net.TRAIN_PIN),dict(version="alternate"),dict(observer=""),
                           dict(loader=""),dict(emitter=""),dict(env=dict(self.env,gpu="other"))):
                self.args.pin = write(self.args.lock,dict(lock,**change))
                with self.assertRaises(ValueError):
                    observer.run(self.args)
            self.args.pin = "a"*64
            with self.assertRaisesRegex(ValueError,"digest"):
                observer.run(self.args)
            raw = b'{"models":{},"models":{}}'
            self.args.lock.write_bytes(raw)
            self.args.pin = digest(raw)
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                observer.run(self.args)
            self.assertFalse(self.args.out.exists())
            blind.assert_not_called()

    def test_training_receipts_and_active_state(self):
        for change in (dict(condition="shape"),dict(arm="reordered"),dict(seed=1218),dict(extra_seed=1217),
                       dict(dtype="float16"),dict(tf32=True),dict(scripts={}),dict(inputs="")):
            self.seal(self.args.tag,config_update=change)
            with self.assertRaises(ValueError):
                observer.verify(self.args)
        for change in (dict(epochs=[]),dict(steps=11455),dict(weights=""),dict(batch=32)):
            self.seal(self.args.tag,training_update=change)
            with self.assertRaises(ValueError):
                observer.verify(self.args)
        for filename in ("config.json","training.json","lines.safetensors"):
            self.seal(self.args.tag)
            (self.state/filename).write_bytes(b"corrupt")
            with patch.object(observer.net,"load") as blind:
                with self.assertRaises(ValueError):
                    observer.run(self.args)
                blind.assert_not_called()
        self.seal(self.args.tag)
        self.args.tag = "shape-1217"
        with self.assertRaises(ValueError):
            observer.verify(self.args)

    def test_restore(self):
        def model():
            return torch.nn.Sequential(torch.nn.BatchNorm1d(2),torch.nn.Dropout(.25),torch.nn.Linear(2,3))
        state = model().state_dict()
        path = self.state/"lines.safetensors"
        with patch.object(observer.net,"LineReader",model):
            save_file(state,path)
            loaded = observer.restore(self.state, observer.net.digest(path))
            self.assertFalse(any(m.training for m in loaded.modules()))
            self.assertTrue(all(torch.equal(w,state[k]) for k,w in loaded.state_dict().items()))
            missing = dict(state)
            del missing["2.bias"]
            for bad in (missing,dict(state,extra=torch.zeros(1)),
                        *(dict(state,**{"2.bias":v}) for v in
                          (torch.zeros(2),torch.zeros(3,dtype=torch.float16),torch.full((3,),float("nan"))))):
                save_file(bad,path)
                with self.assertRaisesRegex(ValueError,"Invalid model"):
                    observer.restore(self.state, observer.net.digest(path))

    def test_restore_full_cpu_architecture(self):
        # An untrained random model, newly created for this test. No study weights.
        original = observer.net.LineReader().eval()
        path = self.state/"lines.safetensors"
        save_file(original.state_dict(),path)
        with torch.inference_mode():
            loaded = observer.restore(self.state,observer.net.digest(path))
            x = torch.full((1,48,512),255,dtype=torch.uint8)
            x[:,8:38,36:270:17] = 0
            inputs = observer.net.transform(x)
            expected, actual = original(inputs), loaded(inputs)
            self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(actual.shape,(1,128,165))
            with self.assertRaisesRegex(ValueError,"Checkpoint changed"):
                observer.restore(self.state,"f"*64)

    def test_fit_manifest_refused_before_restore(self):
        self.seal(self.args.tag)
        write(self.args.blind/"hashes.json",dict(version="hand-lines-fit-v1"))
        with patch.object(observer,"restore") as restore:
            with self.assertRaisesRegex(ValueError,"array manifest"):
                observer.run(self.args)
            restore.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_require_fresh_offline_output(self):
        self.seal(self.args.tag)
        with patch.object(observer,"verify") as verify:
            with patch.dict("os.environ",HF_HUB_OFFLINE="0"):
                with self.assertRaises(ValueError):
                    observer.run(self.args)
            for bad in (self.args.blind/"write",self.args.checkpoint/"write",self.state):
                with self.assertRaises(ValueError):
                    observer.run(Namespace(**dict(vars(self.args),out=bad)))
            verify.assert_not_called()

    def test_original_archive_parity(self):
        # Both implementations see exactly the same CPU tensors and deterministic fake logits.
        # Nonblanks in both margins expose trimming. Ties and repeated IDs distinguish
        # raw frame paths from the collapsed, marker-preserving logical predictions.
        calls = []

        class Toy(torch.nn.Module):
            def forward(self, x):
                n,w = len(x),x.shape[-1]
                self_check(not self.training and x.device.type == "cpu" and not torch.is_grad_enabled())
                calls.append((w,n))
                logits = torch.full((n,w//4,165),-.125)
                logits[:,:,0] = .25
                logits[:,0,162] = 1
                logits[:,1:3,7:9] = 1
                logits[:,4,7] = 1
                logits[:,6,9] = x[:,0,19,22]
                logits[:,-1,164] = 1
                return logits

        self_check = self.assertTrue
        lock = self.seal("stroke-1219")
        arrays = {}
        for w,n in observer.net.BLIND.items():
            data = torch.full((n,48,w),255,dtype=torch.uint8)
            data[:,19,22] = torch.arange(n).remainder(256).byte()
            arrays[w] = data
        previous = Namespace(**dict(vars(self.args),out=Path(self.temp)/"previous",seed=1219))
        with patch.object(observer.net,"load",return_value=arrays) as blind:
            with patch.object(observer.reader,"load_state",return_value=(Toy().eval(),"logical",{})):
                observer.archive.run(previous)
            with patch.object(observer,"restore",return_value=Toy().eval()):
                observer.run(self.args)
        self.assertEqual([c.args for c in blind.call_args_list],[(self.args.blind,False)]*2)
        self.assertEqual([c.args for c in self.runtime.manual_seed.call_args_list],[(1217,)]*2)
        self.assertFalse(self.runtime.backends.cuda.matmul.allow_tf32 or self.runtime.backends.cudnn.benchmark
                         or self.runtime.backends.cudnn.allow_tf32)
        batches = [(w,min(32,n-j)) for w,n in observer.net.BLIND.items() for j in range(0,n,32)]
        self.assertEqual(calls, ([(512,32),(768,32),(1024,32)]+batches)*2)
        out = self.args.out
        summary = json.loads((out/"summary.json").read_bytes())
        self.assertEqual(set(summary["files"]),{"paths.jsonl","predictions.jsonl","logits_512.npy",
                                               "logits_768.npy","logits_1024.npy"})
        self.assertEqual({p.name for p in out.iterdir()},set(summary["files"])|{"summary.json"})
        self.assertEqual(summary["files"],json.loads((previous.out/"summary.json").read_bytes())["files"])
        for name, pin in summary["files"].items():
            self.assertEqual(observer.net.digest(out/name),pin)
        self.assertEqual(summary["lock"],self.args.pin)
        self.assertEqual(summary["source"],lock["observer"])
        self.assertEqual(summary["pins"],lock["models"][self.args.tag])
        self.assertEqual(summary["tag"],self.args.tag)
        self.assertEqual((summary["n"],summary["malformed"],summary["batch"]),(702,1404,32))
        self.assertEqual([(b["width"],b["n"]) for b in summary["batches"]],batches)
        traces = list(map(json.loads,(out/"paths.jsonl").read_bytes().splitlines()))
        predictions = list(map(json.loads,(out/"predictions.jsonl").read_bytes().splitlines()))
        self.assertEqual(len(traces),len(predictions))
        i = 0
        for w,n in observer.net.BLIND.items():
            values = np.load(out/f"logits_{w}.npy",allow_pickle=False,mmap_mode="r")
            self.assertEqual((values.shape,values.dtype.str),((n,w//4,165),"<f4"))
            self.assertTrue(values.flags.c_contiguous)
            self.assertEqual(float(values[0,-2,164]),-.125)
            for index,path in enumerate(values.argmax(axis=-1).tolist()):
                self.assertEqual((path[0],path[-1],path[1:5]),(162,164,[7,7,0,7]))
                self.assertEqual(traces[i],dict(bucket=w,slot=index,path=path,malformed=2))
                ids = [131,7,7] + ([9] if index%256 <= 191 else []) + [137]
                self.assertEqual(predictions[i],dict(bucket=w,slot=index,ids=ids))
                i += 1
        self.assertEqual(i,len(predictions))

    def test_reject_bad_frames_and_schedule(self):
        arrays = {w:torch.zeros((1,48,w),dtype=torch.uint8).expand(n,-1,-1)
                  for w,n in observer.net.BLIND.items()}
        model = Mock(training=False)
        for invalid in ({},dict(reversed(list(arrays.items()))),{**arrays,512:arrays[512][:-1]}):
            with self.assertRaisesRegex(ValueError,"schedule"):
                observer.collect(model,invalid,self.args.out)
        model.assert_not_called()
        for bad in (torch.zeros(32,128,165,dtype=torch.float16),torch.zeros(32,127,165),
                    torch.full((32,128,165),float("inf"))):
            model.return_value = bad
            with self.assertRaisesRegex(ValueError,"Invalid prediction"):
                observer.collect(model,arrays,self.args.out)


if __name__ == "__main__":
    unittest.main()
