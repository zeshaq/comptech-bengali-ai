"""Invented receipts, untrained CPU tensors and a CUDA-free emission replay."""
from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

READY = all(find_spec(p) for p in ("torch","numpy","safetensors"))
if READY:
    import numpy as np
    from safetensors.torch import save_file
    import torch
    import emit_height85 as obs


def pin(s):
    return sha256(s.encode()).hexdigest()


def write(path, record):
    text = json.dumps(record, sort_keys=True)+"\n"
    path.write_text(text)
    return pin(text)


@unittest.skipUnless(READY, "Torch, NumPy and safetensors required")
class Observer(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.args = Namespace(lock=root/"lock", blind=root/"blind", checkpoint=root/"state", out=root/"out")
        self.args.blind.mkdir()
        self.args.checkpoint.mkdir()
        self.path = self.args.checkpoint/"lines.safetensors"
        self.env = dict(gpu=obs.prior.GPU, device="NVIDIA L40S", torch="2.8.0+cu128",
                        cuda="12.8", cudnn=91002, source=obs.TRAINING["line_crnn.py"],
                        order=obs.TRAINING["order.py"])
        self.runtime = Namespace(
            manual_seed=Mock(), float32=torch.float32, uint8=torch.uint8, isfinite=torch.isfinite,
            backends=Namespace(cudnn=Namespace(),cuda=Namespace(matmul=Namespace())),
            cuda=Namespace(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                           max_memory_allocated=Mock(return_value=10), max_memory_reserved=Mock(return_value=20)))
        for module in (obs,obs.prior):
            self.enterContext(patch.object(module,"torch",self.runtime))
        self.enterContext(patch.object(obs.net,"environment",return_value=self.env))
        self.enterContext(patch.dict("os.environ",HF_HUB_OFFLINE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        # Simulate mounting the trainer in an isolated observer checkout.
        # In the integrated tree the actual eighth script must pass too.
        trainer = Path(obs.__file__).resolve().with_name("fit_height85.py")
        if not trainer.exists():
            digest = obs.net.digest
            self.enterContext(patch.object(obs.net,"digest",side_effect=lambda p:
                              obs.TRAINING[trainer.name] if p == trainer else digest(p)))

    def seal(self, tag="uniform-1217", config=None, report=None, state=None):
        self.args.tag = tag
        mode, seed = tag.split("-")
        if state is None:
            self.path.write_bytes(b"invented")
        else:
            save_file(state,self.path)
        info = dict(env=self.env,version=obs.net.NAME,inputs=obs.net.TRAIN_PIN,scripts=obs.TRAINING,
                    condition=mode,augmentation="both",seed=int(seed),extra_seed=int(seed)+61000,
                    arm="logical",dtype="bfloat16",tf32=False,n=11234,params=6767749,batch=64,
                    warmup_steps=537,peak_lr=.0012,start="2025-01-01T00:00:00+00:00",
                    prepared_seconds=1.,init=pin("init"))
        info.update(config or {})
        weights = obs.net.digest(self.path)
        final = dict(info,steps=11456,weights=weights,gate_norm=float(mode=="adaptive"),
                     epochs=[dict(epoch=i,steps=i*179) for i in range(1,65)])
        final.update(report or {})
        roster = {t:{k:pin(t+k) for k in ("config","training","weights")} for t in obs.TAGS}
        roster[tag] = dict(weights=weights,config=write(self.args.checkpoint/"config.json",info),
                           training=write(self.args.checkpoint/"training.json",final))
        lock = dict(version=obs.net.NAME,inputs=obs.net.BLIND_PIN,loader=obs.prior.LOADER,
                    emitter=obs.prior.EMITTER,observer=obs.net.digest(Path(obs.__file__)),
                    schedule=list(obs.TAGS),env=self.env,models=roster,archived=obs.ARCHIVE,
                    inherited=obs.INHERITED,scripts=obs.TRAINING,probe=pin("probe"))
        self.args.pin = write(self.args.lock,lock)
        return lock

    def test_all_six_and_unchanged_sources(self):
        self.assertEqual(obs.TAGS,("uniform-1217","adaptive-1217","adaptive-1218",
                                   "uniform-1218","uniform-1219","adaptive-1219"))
        self.assertEqual(len(obs.TRAINING),8)
        for tag in obs.TAGS:
            lock = self.seal(tag)
            meta, norm = obs.verify(self.args)
            self.assertEqual(meta["pins"],lock["models"][tag])
            self.assertEqual(tag,f"{meta['condition']}-{meta['seed']}")
            self.assertEqual(norm,float(tag.startswith("adaptive")))
        original = obs.net.digest
        with patch.object(obs.net,"digest",side_effect=lambda p:
                          pin("changed") if p.name=="check_height85.py" else original(p)):
            with self.assertRaisesRegex(ValueError,"code"):
                obs.verify(self.args)

    def test_lock_rejected_before_load(self):
        lock = self.seal()
        repeated = deepcopy(lock["models"])
        repeated[obs.TAGS[-1]] = repeated[obs.TAGS[1]]
        with patch.object(obs.reader,"load_file") as loads, patch.object(obs.net,"load") as blind:
            changes = [dict(schedule=lock["schedule"][::-1]),dict(models=repeated),dict(models={}),
                       dict(scripts={}),dict(probe=""),dict(env=dict(self.env,gpu="other"))]
            changes += [{k:pin("changed")} for k in ("archived","inherited","loader","emitter","observer","inputs")]
            for change in changes:
                self.args.pin = write(self.args.lock,dict(lock,**change))
                with self.assertRaises(ValueError):
                    obs.run(self.args)
            self.args.pin = pin("changed")
            with self.assertRaisesRegex(ValueError,"digest"):
                obs.run(self.args)
            self.seal()
            self.args.tag = "adaptive-1217"
            with self.assertRaisesRegex(ValueError,"digest"):
                obs.run(self.args)
            loads.assert_not_called()
            blind.assert_not_called()

    def test_mode_fit_and_norm_guards(self):
        for change in (dict(condition="adaptive"),dict(augmentation="shape"),dict(arm="reordered"),
                       dict(seed=1218),dict(extra_seed=0),dict(tf32=0),dict(params=6766725),
                       dict(scripts={}),dict(gate_norm=0.)):
            self.seal(config=change)
            with self.assertRaises(ValueError):
                obs.verify(self.args)
        for change in (dict(steps=11455),dict(epochs=[]),dict(weights=pin("other")),
                       dict(tf32=0),dict(condition="adaptive"),dict(augmentation="original")):
            self.seal(report=change)
            with self.assertRaises(ValueError):
                obs.verify(self.args)
        for tag in obs.TAGS[:2]:
            for norm in (0 if tag==obs.TAGS[0] else 1,False,None,-1.,float("inf"),float("nan"),
                         float(tag==obs.TAGS[0])):
                self.seal(tag,report=dict(gate_norm=norm))
                with self.assertRaises(ValueError):
                    obs.verify(self.args)
        self.seal()
        self.path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            obs.verify(self.args)

    def test_cpu_models_and_exact_gate(self):
        x = torch.rand((1,1,48,64))
        for mode in obs.height.MODES:
            model = obs.height.attach(obs.net.LineReader(),mode).eval()
            weights = model.state_dict()
            if mode == "adaptive":
                weights[obs.height.GATE].flatten()[:3] = 1.
            norm = math.sqrt(3.) if mode == "adaptive" else 0.
            self.seal(mode+"-1217",report=dict(gate_norm=norm),state=weights)
            meta, measured = obs.verify(self.args)
            loaded = obs.restore(self.args.checkpoint,meta["pins"]["weights"],mode,measured)
            self.assertEqual(loaded.vision.height.enabled,float(mode=="adaptive"))
            self.assertFalse(any(m.training for m in loaded.modules()))
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(x),loaded(x)))
        # A float32 reduction is not an acceptable substitute for the FP64 norm.
        rounded = float(weights[obs.height.GATE].norm())
        self.assertNotEqual(rounded,norm)
        self.seal("adaptive-1217",report=dict(gate_norm=rounded),state=weights)
        with patch.object(obs.net,"load") as blind, patch.object(torch.nn.Module,"load_state_dict") as load:
            with self.assertRaisesRegex(ValueError,"Gate norm"):
                obs.run(self.args)
            blind.assert_not_called()
            load.assert_not_called()
        self.assertFalse(self.args.out.exists())

    def test_missing_broken_and_opposite_gates(self):
        gate = obs.height.GATE
        model = obs.height.attach(obs.net.LineReader(),"uniform")
        state = model.state_dict()
        self.seal()
        digest = obs.net.digest(self.path)
        for value in (None,torch.zeros(1024),state[gate].half(),torch.full_like(state[gate],math.nan),
                      torch.ones_like(state[gate])):
            bad = dict(state)
            if value is None:
                del bad[gate]
            else:
                bad[gate] = value
            with patch.object(obs.reader,"load_file",return_value=bad), self.assertRaises(ValueError):
                obs.restore(self.args.checkpoint,digest,"uniform",0.)
        with patch.object(obs.reader,"load_file",return_value=state):
            with self.assertRaisesRegex(ValueError,"Gate norm"):
                obs.restore(self.args.checkpoint,digest,"adaptive",1.)
            with self.assertRaisesRegex(ValueError,"Checkpoint changed"):
                obs.restore(self.args.checkpoint,pin("other"),"uniform",0.)
        with patch.object(obs.height,"attach",return_value=model), patch.object(obs.reader,"load_file") as load:
            with self.assertRaisesRegex(ValueError,"switch"):
                obs.restore(self.args.checkpoint,digest,"adaptive",1.)
            load.assert_not_called()

    def test_runtime_and_fresh_output_required(self):
        self.seal()
        with patch.object(obs,"verify") as verify:
            for setting in (dict(HF_HUB_OFFLINE="0"),dict(CUBLAS_WORKSPACE_CONFIG=":16:8")):
                with patch.dict("os.environ",**setting), self.assertRaises(ValueError):
                    obs.run(self.args)
            for where in (self.args.blind/"new",self.args.checkpoint/"new",self.args.blind):
                with self.assertRaises(ValueError):
                    obs.run(Namespace(**dict(vars(self.args),out=where)))
            verify.assert_not_called()

    def test_switch_before_and_after_collection(self):
        model = torch.nn.Module().eval()
        model.vision = Namespace(height=Namespace(enabled=0.))
        self.seal("adaptive-1217")

        def reset(current, arrays, out):
            current.vision.height.enabled = 0.
            return {}

        with patch.object(obs.net,"load",return_value={}), patch.object(obs,"restore",return_value=model), \
                patch.object(torch.nn.Module,"cuda",lambda x:x), \
                patch.object(obs.prior,"collect",side_effect=reset) as collect:
            with self.assertRaisesRegex(ValueError,"switch"):
                obs.run(self.args)
            collect.assert_not_called()
            self.assertFalse(self.args.out.exists())
            model.vision.height.enabled = 1.
            with self.assertRaisesRegex(ValueError,"switch"):
                obs.run(self.args)
            collect.assert_called_once()
            self.assertFalse((self.args.out/"summary.json").exists())

    def test_full_cpu_emission_contract(self):
        calls = []

        class Toy(torch.nn.Module):
            vision = Namespace(height=Namespace(enabled=1.))

            def forward(self,x):
                n,w = len(x),x.shape[-1]
                calls.append((w,n))
                logits = torch.zeros(n,w//4,165)
                logits[:,0,162] = logits[:,-1,164] = logits[:,2:4,7] = 1.
                return logits

        lock = self.seal("adaptive-1219")
        arrays = {w:torch.zeros((1,48,w),dtype=torch.uint8).expand(n,-1,-1)
                  for w,n in obs.net.BLIND.items()}
        with patch.object(obs.net,"load",return_value=arrays) as blind, \
                patch.object(obs,"restore",return_value=Toy().eval()) as restore, \
                patch.object(torch.nn.Module,"cuda",lambda x:x), patch.object(torch.Tensor,"cuda",lambda x:x), \
                patch.object(obs.prior,"collect",wraps=obs.prior.collect) as collect:
            obs.run(self.args)
            collect.assert_called_once()
            blind.assert_called_once_with(self.args.blind,False)
            restore.assert_called_once_with(self.args.checkpoint,lock["models"][self.args.tag]["weights"],
                                            "adaptive",1.)
        self.runtime.manual_seed.assert_called_once_with(1217)
        self.assertFalse(self.runtime.backends.cudnn.allow_tf32 or self.runtime.backends.cudnn.benchmark
                         or self.runtime.backends.cuda.matmul.allow_tf32)
        batches = [(w,min(32,n-i)) for w,n in obs.net.BLIND.items() for i in range(0,n,32)]
        self.assertEqual(calls,[(512,32),(768,32),(1024,32)]+batches)
        out = self.args.out
        info = json.loads((out/"summary.json").read_bytes())
        self.assertEqual(set(info),set("env inputs lock pins tag source loader emitter condition seed arm "
                                      "start batch files batches n malformed warmup_seconds dtype tf32 "
                                      "peak_allocated peak_reserved prep_seconds load_seconds".split()))
        self.assertEqual(info["source"],lock["observer"])
        self.assertEqual(info["lock"],self.args.pin)
        self.assertEqual(info["pins"],lock["models"][self.args.tag])
        self.assertEqual((info["n"],info["malformed"],info["batch"]),(702,1404,32))
        self.assertEqual([(b["width"],b["n"]) for b in info["batches"]],batches)
        self.assertEqual(set(info["files"]),{"paths.jsonl","predictions.jsonl","logits_512.npy",
                                             "logits_768.npy","logits_1024.npy"})
        for name,digest in info["files"].items():
            self.assertEqual(obs.net.digest(out/name),digest)
        preds = list(map(json.loads,(out/"predictions.jsonl").read_bytes().splitlines()))
        paths = list(map(json.loads,(out/"paths.jsonl").read_bytes().splitlines()))
        self.assertEqual(len(preds),len(paths))
        i = 0
        for w,n in obs.net.BLIND.items():
            values = np.load(out/f"logits_{w}.npy",allow_pickle=False,mmap_mode="r")
            self.assertEqual((values.shape,values.dtype.str),((n,w//4,165),"<f4"))
            for j,path in enumerate(values.argmax(-1).tolist()):
                self.assertEqual(paths[i],dict(bucket=w,slot=j,path=path,malformed=2))
                self.assertEqual(preds[i],dict(bucket=w,slot=j,ids=[131,7,137]))
                i += 1
        self.assertEqual(i,len(preds))


if __name__ == "__main__":
    unittest.main()
